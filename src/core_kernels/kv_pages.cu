#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "microinfer/check.h"
#include "microinfer/device_ops.h"
#include "microinfer/kv_pages.h"
#include "microinfer/launch.h"
#include "microinfer/quant.h"

namespace microinfer
{
  namespace
  {

    constexpr int kBlockThreads = 256;

    __global__ void
    store_pages_kernel(const __half *__restrict__ keys,
                       const __half *__restrict__ values,
                       const unsigned long long *__restrict__ pages,
                       int page_tokens, size_t row, int start, size_t count)
    {
      for (size_t i =
               static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           i < count; i += static_cast<size_t>(gridDim.x) * blockDim.x)
      {
        const int position = start + static_cast<int>(i / row);
        __half *page =
            reinterpret_cast<__half *>(pages[position / page_tokens]);
        __half *key = page + (position % page_tokens) * row + i % row;
        key[0] = keys[i];
        key[static_cast<size_t>(page_tokens) * row] = values[i];
      }
    }

  } // namespace

  void device::store_pages(const __half *keys, const __half *values,
                           const unsigned long long *pages, int page_tokens,
                           size_t row, int start, int n)
  {
    const size_t count = static_cast<size_t>(n) * row;
    if (count == 0)
    {
      return;
    }
    store_pages_kernel<<<grid_stride_blocks(count, kBlockThreads),
                         kBlockThreads>>>(keys, values, pages, page_tokens, row,
                                          start, count);
    cuda_check(cudaGetLastError(), "store_pages kernel launch");
  }

  std::size_t KVPages::page_bytes_for(int page_tokens, std::size_t kv_width)
  {
    return 2 * static_cast<std::size_t>(page_tokens) * kv_width *
           sizeof(__half);
  }

  bool KVPages::seals_for(Tier tier, const TierMap &tier_map, bool always_seal)
  {
    if (always_seal || tier != Tier::FP16)
    {
      return true;
    }
    for (const auto &row : tier_map)
    {
      for (Tier t : row)
      {
        if (t != tier)
        {
          return true;
        }
      }
    }
    return false;
  }

  KVPages::KVPages(PagedKVCache &allocator, int layers, int page_tokens,
                   int kv_heads, int head_dim, Tier tier, Halves halves,
                   TierMap tier_map, bool always_seal)
      : allocator_(allocator), layers_(layers), page_tokens_(page_tokens),
        kv_heads_(kv_heads), head_dim_(head_dim),
        kv_width_(static_cast<std::size_t>(kv_heads) * head_dim), tier_(tier),
        halves_(halves),
        storage_tier_(tier != Tier::FP16 && halves != Halves::Both ? Tier::FP16
                                                                   : tier),
        tier_map_(std::move(tier_map)),
        current_open_(layers > 0 ? layers : 0, 0),
        attend_open_(layers > 0 ? layers : 0, 0),
        sealed_(layers > 0 ? layers : 0, 0),
        shadows_(page_bytes_for(page_tokens, kv_width_))
  {
    if (layers <= 0 || page_tokens <= 0 || kv_heads <= 0 || head_dim <= 0)
    {
      throw std::invalid_argument(
          "layers, page_tokens, kv_heads and head_dim must be positive");
    }
    if (tier == Tier::FP16 && halves != Halves::Both)
    {
      throw std::invalid_argument(
          "only a quantised tier can quantise one half of a page");
    }
    if (!tier_map_.empty() && static_cast<int>(tier_map_.size()) != layers)
    {
      throw std::invalid_argument("a tier map needs a row for every layer: " +
                                  std::to_string(tier_map_.size()) +
                                  " rows for " + std::to_string(layers) +
                                  " layers");
    }
    // A diagnostic's round trip is at the cache's one tier by its
    // definition, so a map has nothing to say to it.
    if (!tier_map_.empty() && halves != Halves::Both)
    {
      throw std::invalid_argument(
          "a diagnostic Halves rounds every page at the cache's one tier, and "
          "takes no tier map");
    }
    may_be_at_[static_cast<int>(storage_tier_)] = true;
    for (const auto &row : tier_map_)
    {
      for (Tier t : row)
      {
        may_be_at_[static_cast<int>(t)] = true;
        mixed_ = mixed_ || t != tier;
      }
    }
    seals_ = seals_for(tier, tier_map_, always_seal);
    page_bytes_ = bytes_at(storage_tier_);
    for (int t = 0; t < kTierCount; ++t)
    {
      if (may_be_at_[t])
      {
        require_page_size(static_cast<Tier>(t), "a page of positions");
      }
    }
    if (seals_)
    {
      require_page_size(Tier::FP16, "an open page");
    }
    if (halves != Halves::Both)
    {
      scratch_page_ = std::make_unique<DeviceBuffer>(bytes_at(tier));
      scratch_halves_ = std::make_unique<DeviceBuffer>(bytes_at(Tier::FP16));
    }
  }

  void KVPages::require_layer(int layer) const
  {
    if (layer < 0 || layer >= layers_)
    {
      throw std::out_of_range("layer " + std::to_string(layer) + " of " +
                              std::to_string(layers_));
    }
  }

  std::size_t KVPages::bytes_at(Tier tier) const
  {
    return tier == Tier::FP16
               ? page_bytes_for(page_tokens_, kv_width_)
               : quantised_page_layout(tier, page_tokens_, kv_heads_, head_dim_)
                     .page_bytes;
  }

  void KVPages::require_page_size(Tier tier, const char *what) const
  {
    const std::size_t needed = bytes_at(tier);
    if (allocator_.page_bytes(tier) != needed)
    {
      throw std::invalid_argument(
          std::string("the allocator's ") + tier_name(tier) + " pages hold " +
          std::to_string(allocator_.page_bytes(tier)) + " bytes; " + what +
          " of " + std::to_string(page_tokens_) + " positions at " +
          std::to_string(kv_width_) + " elements needs " +
          std::to_string(needed));
    }
  }

  KVPages::~KVPages()
  {
    // A destructor cannot throw, and a page this cache allocated is always
    // freeable; an error here would mean the allocator itself is broken.
    try
    {
      for (int page = pages_ - 1; page >= 0; --page)
      {
        for (int layer = layers_ - 1; layer >= 0; --layer)
        {
          if (!evicted({layer, page}) && !offloaded({layer, page}))
          {
            allocator_.free({layer, page});
          }
        }
      }
      if (open_pages_)
      {
        for (int k = static_cast<int>(kOpenPages.size()) - 1; k >= 0; --k)
        {
          for (int layer = layers_ - 1; layer >= 0; --layer)
          {
            allocator_.free({layer, kOpenPages[k]});
          }
        }
      }
    }
    catch (...)
    {
    }
  }

  void KVPages::reserve(int tokens)
  {
    // What this call takes, in order, so that a failure gives it all back
    // newest first, and the cache is as it was.
    std::vector<PageKey> taken;
    try
    {
      if (seals() && !open_pages_ && tokens > 0)
      {
        for (int page : kOpenPages)
        {
          for (int layer = 0; layer < layers_; ++layer)
          {
            allocator_.allocate({layer, page}, Tier::FP16);
            taken.push_back({layer, page});
          }
        }
      }
      // In a cache that seals, a page is taken only once all its positions
      // are coming: until then they are an open page's.
      const int needed = seals() ? tokens / page_tokens_
                                 : (tokens + page_tokens_ - 1) / page_tokens_;
      for (int page = pages_; page < needed; ++page)
      {
        for (int layer = 0; layer < layers_; ++layer)
        {
          allocator_.allocate({layer, page}, birth_tier(layer, page));
          taken.push_back({layer, page});
        }
      }
      if (seals() && tokens > 0)
      {
        open_pages_ = true;
      }
      pages_ = needed > pages_ ? needed : pages_;
    }
    catch (...)
    {
      while (!taken.empty())
      {
        allocator_.free(taken.back());
        taken.pop_back();
      }
      throw;
    }
  }

  Tier KVPages::birth_tier(int layer, int page) const
  {
    if (layer >= 0 && layer < static_cast<int>(tier_map_.size()) && page >= 0 &&
        page < static_cast<int>(tier_map_[layer].size()))
    {
      return tier_map_[layer][page];
    }
    return storage_tier_;
  }

  Tier KVPages::page_tier(PageKey key) const
  {
    return allocator_.locate(key).tier;
  }

  namespace
  {
    // A page of positions' index into a (layers, pages) map, or -1 for a
    // key outside it: an open page, or one staged by a batch.
    long long map_index(PageKey key, int layers, int pages)
    {
      if (key.layer < 0 || key.layer >= layers || key.page_index < 0 ||
          key.page_index >= pages)
      {
        return -1;
      }
      return static_cast<long long>(key.layer) * pages + key.page_index;
    }
  } // namespace

  void KVPages::tiers_into(std::int8_t *out) const
  {
    const std::size_t n = static_cast<std::size_t>(layers_) * pages_;
    std::fill(out, out + n, std::int8_t{-1});
    for (int t = 0; t < kTierCount; ++t)
    {
      for (const PageKey &key : allocator_.pages(static_cast<Tier>(t)))
      {
        const long long i = map_index(key, layers_, pages_);
        if (i >= 0)
        {
          out[i] = static_cast<std::int8_t>(t);
        }
      }
    }
    for (const PageKey &key : evicted_)
    {
      const long long i = map_index(key, layers_, pages_);
      if (i >= 0)
      {
        out[i] = static_cast<std::int8_t>(kTierCount);
      }
    }
    for (const PageKey &key : offloaded_)
    {
      const long long i = map_index(key, layers_, pages_);
      if (i >= 0)
      {
        out[i] = static_cast<std::int8_t>(kOffloadedPlace);
      }
    }
    for (std::size_t i = 0; i < n; ++i)
    {
      if (out[i] < 0)
      {
        const PageKey key{static_cast<int>(i / pages_),
                          static_cast<int>(i % pages_)};
        page_tier(key); // PageNotFound, as one page's read would be
      }
    }
  }

  void KVPages::shadowed_into(bool *out) const
  {
    std::fill(out, out + static_cast<std::size_t>(layers_) * pages_, false);
    for (const PageKey &key : shadows_.keys())
    {
      const long long i = map_index(key, layers_, pages_);
      if (i >= 0 && !evicted(key) && !offloaded(key))
      {
        out[i] = true;
      }
    }
  }

  KVPages::ResolvedPage KVPages::resolve_page(PageKey key) const
  {
    const Tier tier = allocator_.locate(key).tier;
    return {tier, allocator_.address(key, allocator_.page_bytes(tier))};
  }

  KVPages::LayerTable KVPages::resolve(int layer)
  {
    require_layer(layer);
    // At a quantised tier a cache can hold no page of positions yet, while
    // its first page fills in an open page; then there is no table.
    if (pages_ == 0)
    {
      return {nullptr, nullptr};
    }
    if (resolved_pages_ != pages_ ||
        resolved_generation_ != allocator_.generation_)
    {
      if (pages_ > table_stride_)
      {
        // Room to grow before the next reallocation. Freeing the old buffer
        // waits for launches that may still read it, as cudaFree does.
        table_stride_ = pages_ > 2 * table_stride_ ? pages_ : 2 * table_stride_;
        tables_ = std::make_unique<DeviceBuffer>(
            static_cast<size_t>(layers_) * table_stride_ *
            (sizeof(unsigned long long) + sizeof(std::uint8_t)));
      }
      // The addresses of every layer's pages, then each page's tier, in the
      // same order: one buffer, one upload.
      const size_t entries = static_cast<size_t>(layers_) * table_stride_;
      std::vector<unsigned long long> host(
          entries + (entries + sizeof(unsigned long long) - 1) /
                        sizeof(unsigned long long),
          0);
      auto *tiers = reinterpret_cast<std::uint8_t *>(host.data() + entries);
      for (int l = 0; l < layers_; ++l)
      {
        for (int page = 0; page < pages_; ++page)
        {
          const size_t at = static_cast<size_t>(l) * table_stride_ + page;
          // An evicted page has no address, and attention reads it as it
          // reads a masked one: not at all (#160).
          if (evicted({l, page}))
          {
            tiers[at] = device::kUnreadPage;
            continue;
          }
          // An offloaded page is its shadow, read at FP16 where it lies, in
          // mapped host memory (#217). Its address never moves.
          if (offloaded({l, page}))
          {
            host[at] = reinterpret_cast<unsigned long long>(
                shadows_.device_shadow({l, page}));
            tiers[at] = static_cast<std::uint8_t>(Tier::FP16);
            continue;
          }
          const ResolvedPage resolved = resolve_page({l, page});
          host[at] = resolved.address;
          tiers[at] = masked({l, page})
                          ? device::kUnreadPage
                          : static_cast<std::uint8_t>(resolved.tier);
        }
      }
      // On the legacy default stream, so ordered after every launch already
      // enqueued, which may still be reading the tables this overwrites.
      // Moving to other streams would have to order this explicitly.
      cuda_check(cudaMemcpy(tables_->raw(), host.data(),
                            entries * (sizeof(unsigned long long) +
                                       sizeof(std::uint8_t)),
                            cudaMemcpyHostToDevice),
                 "cudaMemcpy page tables host-to-device");
      resolved_pages_ = pages_;
      resolved_generation_ = allocator_.generation_;
    }
    // table_stride_ as it is now, after any growth above.
    const size_t entries = static_cast<size_t>(layers_) * table_stride_;
    const size_t at = static_cast<size_t>(layer) * table_stride_;
    return {tables_->as<const unsigned long long>() + at,
            tables_->as<const std::uint8_t>() +
                entries * sizeof(unsigned long long) + at};
  }

  __half *KVPages::open_page(int layer, int which)
  {
    return reinterpret_cast<__half *>(
        resolve_page({layer, kOpenPages[which]}).address);
  }

  void KVPages::store(int layer, const __half *keys, const __half *values,
                      int start, int n)
  {
    if (start < 0 || n < 0 || start + n > capacity_tokens())
    {
      throw std::out_of_range(
          "positions [" + std::to_string(start) + ", " +
          std::to_string(start + n) + ") are not all on pages; " +
          std::to_string(capacity_tokens()) + " positions are reserved");
    }
    require_layer(layer);
    if (n == 0)
    {
      return;
    }
    if (seals())
    {
      store_sealed(layer, keys, values, start, n);
      return;
    }
    device::store_pages(keys, values, resolve(layer).pages, page_tokens_,
                        kv_width_, start, n);
  }

  void KVPages::seal(int layer, int span, const __half *keys,
                     const __half *values)
  {
    // Resolved here, between allocator operations, and used at once: nothing
    // below allocates or frees. The page is sealed at the tier the page
    // table records for it.
    const ResolvedPage resolved = resolve_page({layer, span});
    auto *page = reinterpret_cast<std::uint8_t *>(resolved.address);
    sealed_[layer] = std::max(sealed_[layer], span + 1);
    if (halves_ == Halves::Both && resolved.tier == Tier::FP16)
    {
      // A page born at FP16 in a cache that seals: its rows as they came,
      // as the FP16 layout holds them.
      copy_rows(reinterpret_cast<__half *>(page), keys, values);
      return;
    }
    if (halves_ == Halves::Both)
    {
      device::quantise_page(keys, values, page, resolved.tier, page_tokens_,
                            page_tokens_, kv_heads_, head_dim_);
      return;
    }
    // The diagnostic: the tier's round trip for one half, the other as it
    // came, both into an FP16 page. The round trip's tier is the cache's,
    // tier_, by definition of the diagnostic; the page it writes is FP16.
    const std::size_t half = static_cast<std::size_t>(page_tokens_) * kv_width_;
    auto *round_trip = scratch_halves_->as<__half>();
    device::quantise_page(keys, values, scratch_page_->as<std::uint8_t>(),
                          tier_, page_tokens_, page_tokens_, kv_heads_,
                          head_dim_);
    device::dequantise_page(scratch_page_->as<const std::uint8_t>(), round_trip,
                            round_trip + half, tier_, page_tokens_, kv_heads_,
                            head_dim_);
    const __half *k = halves_ == Halves::Keys ? round_trip : keys;
    const __half *v = halves_ == Halves::Values ? round_trip + half : values;
    copy_rows(reinterpret_cast<__half *>(page), k, v);
  }

  void KVPages::copy_rows(__half *page, const __half *keys,
                          const __half *values)
  {
    const std::size_t half = static_cast<std::size_t>(page_tokens_) * kv_width_;
    const std::size_t bytes = half * sizeof(__half);
    cuda_check(cudaMemcpy(page, keys, bytes, cudaMemcpyDeviceToDevice),
               "cudaMemcpy sealed keys");
    cuda_check(cudaMemcpy(page + half, values, bytes, cudaMemcpyDeviceToDevice),
               "cudaMemcpy sealed values");
  }

  void KVPages::store_sealed(int layer, const __half *keys,
                             const __half *values, int start, int n)
  {
    const std::size_t half = static_cast<std::size_t>(page_tokens_) * kv_width_;
    const int first = start / page_tokens_;
    // The open page holding the first page's earlier positions, if it has
    // any. Attention will read them there, so a later page of this store
    // must go into the other open page.
    const int current = current_open_[layer];
    attend_open_[layer] = current;

    const int end = start + n;
    for (int at = start; at < end;)
    {
      const int span = at / page_tokens_;
      const int span_start = span * page_tokens_;
      const int take = std::min(end, span_start + page_tokens_) - at;
      const std::size_t from = static_cast<std::size_t>(at - start) * kv_width_;
      if (take == page_tokens_)
      {
        seal(layer, span, keys + from, values + from);
      }
      else
      {
        const int which = span == first ? current : 1 - current;
        __half *open = open_page(layer, which);
        const std::size_t row = static_cast<std::size_t>(at - span_start);
        const std::size_t bytes = take * kv_width_ * sizeof(__half);
        cuda_check(cudaMemcpy(open + row * kv_width_, keys + from, bytes,
                              cudaMemcpyDeviceToDevice),
                   "cudaMemcpy keys into an open page");
        cuda_check(cudaMemcpy(open + half + row * kv_width_, values + from,
                              bytes, cudaMemcpyDeviceToDevice),
                   "cudaMemcpy values into an open page");
        if (at + take == span_start + page_tokens_)
        {
          seal(layer, span, open, open + half);
        }
        current_open_[layer] = which;
      }
      at += take;
    }
  }

  PageKey KVPages::require_movable(int layer, int page, const char *verb) const
  {
    if (!seals())
    {
      throw std::invalid_argument(
          std::string("only a cache that seals can ") + verb +
          " a page: in one that does not, every page is FP16 and its last is "
          "still being written (ADR-0011)");
    }
    if (halves_ != Halves::Both)
    {
      throw std::invalid_argument(
          std::string("a diagnostic Halves stores every page at FP16 by its "
                      "definition; none can ") +
          verb);
    }
    require_layer(layer);
    if (page < 0 || page >= pages_)
    {
      throw std::invalid_argument(page_name({layer, page}) +
                                  " is not a page of positions this cache "
                                  "holds; only one of those moves");
    }
    if (page >= sealed_[layer])
    {
      throw std::invalid_argument(
          page_name({layer, page}) +
          " is not sealed: its positions are reserved, not all stored");
    }
    return {layer, page};
  }

  PageKey KVPages::require_held(int layer, int page, const char *verb) const
  {
    const PageKey key = require_movable(layer, page, verb);
    if (evicted(key))
    {
      throw std::invalid_argument(page_name(key) +
                                  " is evicted: its positions are gone, and "
                                  "nothing can " +
                                  verb + " it (#160)");
    }
    if (offloaded(key))
    {
      throw std::invalid_argument(page_name(key) +
                                  " is offloaded: it is read from host memory "
                                  "at FP16 for good, and nothing can " +
                                  verb + " it (#217)");
    }
    return key;
  }

  void KVPages::offload(int layer, int page)
  {
    offload_pages({PageKey{layer, page}});
  }

  void KVPages::offload_pages(const std::vector<PageKey> &keys)
  {
    // Every page is checked before any moves, so a refusal changes nothing.
    std::set<PageKey> named;
    std::size_t unshadowed = 0;
    for (const PageKey &asked : keys)
    {
      const PageKey key =
          require_held(asked.layer, asked.page_index, "offload");
      if (!named.insert(key).second)
      {
        throw std::invalid_argument(
            page_name(key) + " is named twice; a page is offloaded once");
      }
      if (masked(key))
      {
        throw std::invalid_argument(
            page_name(key) +
            " is masked, the reference an eviction is measured against; "
            "offload another cache's page");
      }
      if (!shadows_.contains(key))
      {
        // Below FP16 a page's own bytes are codes: its FP16 bytes are only
        // ever its shadow's, which a page born at a quantised tier never had.
        const Tier tier = page_tier(key);
        if (tier != Tier::FP16)
        {
          throw std::invalid_argument(
              page_name(key) + " was born at " + tier_name(tier) +
              " and has no FP16 bytes to offload; only a page sealed at FP16 "
              "does");
        }
        ++unshadowed;
      }
    }
    shadows_.reserve(unshadowed);
    for (const PageKey &key : keys)
    {
      if (!shadows_.contains(key))
      {
        // Synchronous, after every launch already enqueued, which may still
        // read the page. The address is resolved now: the free before it
        // may have moved the page.
        shadows_.take(
            key, reinterpret_cast<const void *>(resolve_page(key).address));
      }
      // The free waits for the device as evict's does, moves the tier's
      // tail into the slot and advances the allocator's generation, so the
      // next launch resolves the tables anew, this page at its shadow.
      allocator_.free(key);
      offloaded_.insert(key);
    }
  }

  void KVPages::spill(int layer, int n, __half *keys, __half *values) const
  {
    require_layer(layer);
    if (seals_ || storage_tier_ != Tier::FP16)
    {
      throw std::logic_error(
          "a spill copies the FP16 pages of a cache that does not seal (#218)");
    }
    if (n < 0 || n > pages_ * page_tokens_)
    {
      throw std::out_of_range("spill " + std::to_string(n) + " positions of " +
                              std::to_string(pages_ * page_tokens_) + " held");
    }
    const std::size_t row_bytes = kv_width_ * sizeof(__half);
    const std::size_t half_bytes =
        static_cast<std::size_t>(page_tokens_) * row_bytes;
    std::vector<std::uint8_t> page(2 * half_bytes);
    for (int i = 0; i * page_tokens_ < n; ++i)
    {
      const ResolvedPage resolved = resolve_page({layer, i});
      cuda_check(cudaMemcpy(page.data(),
                            reinterpret_cast<const void *>(resolved.address),
                            page.size(), cudaMemcpyDeviceToHost),
                 "cudaMemcpy a page spilled device-to-host");
      const int rows = std::min(page_tokens_, n - i * page_tokens_);
      const std::size_t at =
          static_cast<std::size_t>(i) * page_tokens_ * kv_width_;
      std::memcpy(keys + at, page.data(), rows * row_bytes);
      std::memcpy(values + at, page.data() + half_bytes, rows * row_bytes);
    }
  }

  void KVPages::evict(int layer, int page)
  {
    const PageKey key = require_held(layer, page, "evict");
    if (masked(key))
    {
      throw std::invalid_argument(
          page_name(key) +
          " is masked, the reference an eviction is measured against; "
          "evict another cache's page");
    }
    // The free moves the tier's tail into the slot and advances the
    // allocator's generation, so the next launch resolves the tables anew.
    allocator_.free(key);
    evicted_.insert(key);
  }

  void KVPages::mask(int layer, int page)
  {
    const PageKey key = require_held(layer, page, "mask");
    masked_.insert(key);
    resolved_pages_ = -1; // the allocator's generation has not moved
  }

  std::string KVPages::page_name(PageKey key)
  {
    return "page " + std::to_string(key.page_index) + " of layer " +
           std::to_string(key.layer);
  }

  void KVPages::downgrade(int layer, int page, Tier target)
  {
    const PageKey key = require_held(layer, page, "downgrade");
    const Tier current = page_tier(key);
    if (!is_lower(target, current))
    {
      throw std::invalid_argument(page_name(key) + " is at " +
                                  tier_name(current) +
                                  "; a downgrade is to a lower tier, and " +
                                  tier_name(target) + " is not");
    }
    // Below FP16 the page's own bytes are codes, and a downgrade quantises
    // from FP16 only (#95): from the page's shadow, which a page born at a
    // quantised tier never had.
    if (current != Tier::FP16 && !shadows_.contains(key))
    {
      throw std::invalid_argument(
          page_name(key) + " was born at " + tier_name(current) +
          " and has no FP16 shadow to quantise from; only a page sealed at "
          "FP16 downgrades");
    }
    move(key, current, target);
  }

  void KVPages::upgrade(int layer, int page, Tier target)
  {
    const PageKey key = require_held(layer, page, "upgrade");
    const Tier current = page_tier(key);
    if (!is_lower(current, target))
    {
      throw std::invalid_argument(page_name(key) + " is at " +
                                  tier_name(current) +
                                  "; an upgrade is to a higher tier, and " +
                                  tier_name(target) + " is not");
    }
    // An upgrade restores what the codes lost from the page's shadow
    // (#96): dequantising them would recover nothing.
    if (!shadows_.contains(key))
    {
      throw std::invalid_argument(page_name(key) + " was born at " +
                                  tier_name(current) +
                                  " and has no FP16 shadow to restore it from");
    }
    move(key, current, target);
  }

  void KVPages::move(PageKey key, Tier current, Tier target)
  {
    require_page_size(target, "a page of positions");
    // What the device was given before this move is finished first, so that
    // the move's time is its own (#97). Its last free synchronises anyway.
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize before a move");
    using Clock = std::chrono::steady_clock;
    const Clock::time_point began = Clock::now();
    double shadow_seconds = 0.0;
    // The FP16 bytes the page at `target` is made from: the page itself
    // while it is FP16, its shadow once it is not (#95, #96). A page at a
    // quantised tier T is then always quantise_page(FP16, T), and a page
    // back at FP16 is its shadow.
    const bool from_shadow = current != Tier::FP16;
    // An FP16 page to upload the shadow to, to quantise from, only when
    // the target is quantised: an FP16 target is the shadow itself.
    const bool upload_shadow = from_shadow && target != Tier::FP16;

    // 1. The page at its target tier, under a key of its own while the
    // page it replaces is still read; and, when the shadow is to be
    // quantised, the upload page, from the allocator too, so that the
    // cache's memory is all the allocator's (ADR-0007), freed again before
    // this returns. If an allocation fails, nothing has changed.
    const PageKey staged{key.layer, kStagingPage};
    const PageKey upload{key.layer, kShadowUploadPage};
    allocator_.allocate(staged, target);
    if (upload_shadow)
    {
      try
      {
        allocator_.allocate(upload, Tier::FP16);
      }
      catch (...)
      {
        allocator_.free(staged);
        throw;
      }
    }
    try
    {
      // 2. The page's bytes at `target`. Before its first downgrade the
      // page's FP16 bytes go to its shadow (#94), and the copy is complete
      // before the page is freed below. Pages are resolved here, between
      // allocator operations, and used at once.
      const std::size_t fp16_bytes = bytes_at(Tier::FP16);
      auto *staged_bytes =
          reinterpret_cast<std::uint8_t *>(resolve_page(staged).address);
      if (!from_shadow && !shadows_.contains(key))
      {
        const Clock::time_point copying = Clock::now();
        shadows_.take(
            key, reinterpret_cast<const void *>(resolve_page(key).address));
        shadow_seconds =
            std::chrono::duration<double>(Clock::now() - copying).count();
      }
      // The FP16 bytes to quantise, or, for an FP16 target, the new page's
      // own: the page itself while it is FP16; else its shadow, copied into
      // the new page at FP16, or into the upload page to quantise from.
      const void *rows = nullptr;
      if (from_shadow)
      {
        void *to = target == Tier::FP16
                       ? static_cast<void *>(staged_bytes)
                       : reinterpret_cast<void *>(resolve_page(upload).address);
        const Clock::time_point copying = Clock::now();
        cuda_check(cudaMemcpy(to, shadows_.shadow(key), fp16_bytes,
                              cudaMemcpyHostToDevice),
                   "cudaMemcpy a page's FP16 shadow host-to-device");
        shadow_seconds =
            std::chrono::duration<double>(Clock::now() - copying).count();
        rows = to;
      }
      else
      {
        rows = reinterpret_cast<const void *>(resolve_page(key).address);
      }
      if (target != Tier::FP16)
      {
        const auto *keys = static_cast<const __half *>(rows);
        device::quantise_page(
            keys, keys + static_cast<std::size_t>(page_tokens_) * kv_width_,
            staged_bytes, target, page_tokens_, page_tokens_, kv_heads_,
            head_dim_);
      }
      // The upload page is FP16's tail, so its free moves nothing, and it
      // synchronises, so the quantisation has read it before it goes.
      if (upload_shadow)
      {
        allocator_.free(upload);
      }
    }
    catch (...)
    {
      if (upload_shadow && allocator_.contains(upload))
      {
        allocator_.free(upload);
      }
      allocator_.free(staged);
      throw;
    }
    // 3 and 4. The page table names the new page, and the old page is
    // freed, its tier's tail moving into the slot (ADR-0007). The free's
    // copy is ordered after the quantisation on the legacy default stream,
    // and it synchronises before any granule is unmapped.
    allocator_.replace(key, staged);
    may_be_at_[static_cast<int>(target)] = true;
    last_move_ =
        MoveRecord{key,
                   current,
                   target,
                   bytes_at(current),
                   bytes_at(target),
                   std::chrono::duration<double>(Clock::now() - began).count(),
                   shadow_seconds};
  }

  void KVPages::move_pages(const std::vector<PageMove> &moves)
  {
    // Everything is checked before anything changes.
    std::vector<PageKey> keys;
    std::vector<Tier> current;
    std::set<PageKey> named;
    for (const PageMove &m : moves)
    {
      const PageKey key = require_held(m.key.layer, m.key.page_index, "move");
      if (!named.insert(key).second)
      {
        throw std::invalid_argument(
            page_name(key) + " is named twice in one batch; a batch "
                             "moves a page once, to the tier it ends at");
      }
      const Tier from = page_tier(key);
      if (from == m.target)
      {
        throw std::invalid_argument(page_name(key) + " is already at " +
                                    tier_name(from));
      }
      if (from != Tier::FP16 && !shadows_.contains(key))
      {
        throw std::invalid_argument(
            page_name(key) + " was born at " + tier_name(from) +
            " and has no FP16 shadow to move from; only a page sealed at "
            "FP16 moves");
      }
      require_page_size(m.target, "a page of positions");
      keys.push_back(key);
      current.push_back(from);
    }
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize before a batch");
    using Clock = std::chrono::steady_clock;
    const Clock::time_point began = Clock::now();
    const std::size_t n = moves.size();
    if (n == 0)
    {
      last_batch_ = BatchRecord{0, 0, 0.0};
      return;
    }

    // 1. The device memory for the work's addresses, every new page under
    // a key of its own, and room for the shadows the batch takes. If an
    // allocation fails, those made are given back, each new page its
    // tier's tail, and nothing else has changed.
    std::size_t first_downgrades = 0;
    for (std::size_t i = 0; i < n; ++i)
    {
      first_downgrades +=
          current[i] == Tier::FP16 && !shadows_.contains(keys[i]);
    }
    // A shadow's source and destination, and every move's.
    DeviceBuffer addresses(2 * (first_downgrades + n) * sizeof(void *));
    std::vector<PageKey> staged;
    try
    {
      for (std::size_t i = 0; i < n; ++i)
      {
        const PageKey stage{keys[i].layer,
                            kBatchStagingPage - static_cast<int>(i)};
        allocator_.allocate(stage, moves[i].target);
        staged.push_back(stage);
      }
      shadows_.reserve(first_downgrades);
    }
    catch (...)
    {
      allocator_.free_pages(staged);
      throw;
    }

    // 2. The device's work, enqueued in order on the legacy default stream:
    // the shadows, then each target tier's pages, all of it reading pages
    // before any is freed. Addresses are resolved here, after the last
    // allocation, and used at once.
    std::vector<const void *> shadow_from, restore_from;
    std::vector<void *> shadow_to, restore_to;
    std::array<std::vector<const void *>, kTierCount> rows;
    std::array<std::vector<void *>, kTierCount> pages;
    for (std::size_t i = 0; i < n; ++i)
    {
      const PageKey key = keys[i];
      void *to = reinterpret_cast<void *>(resolve_page(staged[i]).address);
      const void *fp16 = nullptr;
      if (current[i] == Tier::FP16)
      {
        fp16 = reinterpret_cast<const void *>(resolve_page(key).address);
        if (!shadows_.contains(key))
        {
          shadow_from.push_back(fp16);
          shadow_to.push_back(shadows_.add(key));
        }
      }
      else
      {
        fp16 = shadows_.device_shadow(key);
      }
      const Tier target = moves[i].target;
      if (target == Tier::FP16)
      {
        restore_from.push_back(fp16);
        restore_to.push_back(to);
      }
      else
      {
        rows[static_cast<int>(target)].push_back(fp16);
        pages[static_cast<int>(target)].push_back(to);
      }
    }
    // Every array of addresses, on the device in one copy.
    std::vector<const void *> table;
    const auto place = [&table](const auto &from, const auto &to)
    {
      const std::size_t at = table.size();
      table.insert(table.end(), from.begin(), from.end());
      table.insert(table.end(), to.begin(), to.end());
      return at;
    };
    const std::size_t shadow_at = place(shadow_from, shadow_to);
    const std::size_t restore_at = place(restore_from, restore_to);
    std::array<std::size_t, kTierCount> tier_at{};
    for (int t = 0; t < kTierCount; ++t)
    {
      tier_at[t] = place(rows[t], pages[t]);
    }
    cuda_check(cudaMemcpy(addresses.raw(), table.data(),
                          table.size() * sizeof(void *),
                          cudaMemcpyHostToDevice),
               "cudaMemcpy a batch's page addresses");
    const auto *on_device = addresses.as<const void *const>();
    const auto writable = [](const void *const *p)
    { return const_cast<void *const *>(p); };
    const std::size_t fp16_bytes = bytes_at(Tier::FP16);
    // Pages and shadows sit at multiples of their size from aligned bases.
    const bool aligned = fp16_bytes % 16 == 0;
    device::copy_pages(on_device + shadow_at,
                       writable(on_device + shadow_at + shadow_from.size()),
                       fp16_bytes, static_cast<int>(shadow_from.size()),
                       aligned);
    device::copy_pages(on_device + restore_at,
                       writable(on_device + restore_at + restore_from.size()),
                       fp16_bytes, static_cast<int>(restore_from.size()),
                       aligned);
    for (int t = 0; t < kTierCount; ++t)
    {
      if (rows[t].empty())
      {
        continue;
      }
      device::quantise_pages(
          reinterpret_cast<const __half *const *>(on_device + tier_at[t]),
          reinterpret_cast<std::uint8_t *const *>(
              writable(on_device + tier_at[t] + rows[t].size())),
          static_cast<int>(rows[t].size()), static_cast<Tier>(t), page_tokens_,
          kv_heads_, head_dim_);
    }

    // 3 and 4. The page table names the new pages, and the old ones are
    // freed together; the frees' copies are ordered after the work above,
    // and synchronised before any granule goes. The shadows' copies are
    // complete with them.
    std::vector<std::pair<PageKey, PageKey>> pairs;
    for (std::size_t i = 0; i < n; ++i)
    {
      pairs.emplace_back(keys[i], staged[i]);
      may_be_at_[static_cast<int>(moves[i].target)] = true;
    }
    try
    {
      allocator_.replace_pages(pairs);
    }
    catch (...)
    {
      // The old pages are all still held and named: the new ones, their
      // tiers' tails still, go back. A shadow taken is kept, the page's
      // FP16 bytes, as a downgrade that fails after taking it keeps its.
      cuda_check(cudaDeviceSynchronize(),
                 "cudaDeviceSynchronize after a failed batch");
      allocator_.free_pages(staged);
      throw;
    }
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize after a batch");
    last_batch_ = BatchRecord{
        n, shadow_from.size(),
        std::chrono::duration<double>(Clock::now() - began).count()};
  }

  void KVPages::attention(int layer, const __half *q, const __half *k_bias,
                          const RopeTable *rope, __half *out, int seq_q,
                          int seq_k, int heads, int kv_heads, int head_dim,
                          const __half *keys, const __half *values, float *mass,
                          float *partials)
  {
    if (static_cast<std::size_t>(kv_heads) * head_dim != kv_width_)
    {
      throw std::invalid_argument(
          "kv_heads * head_dim is " + std::to_string(kv_heads * head_dim) +
          "; this cache holds " + std::to_string(kv_width_) + " per token");
    }
    if (seq_k < 0 || seq_k > capacity_tokens())
    {
      throw std::out_of_range(
          "seq_k " + std::to_string(seq_k) + " exceeds the " +
          std::to_string(capacity_tokens()) + " positions on pages");
    }
    if (seq_q <= 0)
    {
      return;
    }
    if (!seals())
    {
      device::attention_paged(q, resolve(layer).pages, page_tokens_, k_bias,
                              rope, out, seq_q, seq_k, heads, kv_heads,
                              head_dim, mass, partials);
      return;
    }
    if (keys == nullptr || values == nullptr)
    {
      throw std::invalid_argument(
          "attention at a quantised tier reads each query's own page from "
          "the rows the queries stored; pass them");
    }
    if (!open_pages_)
    {
      throw std::logic_error("attention before any position was reserved");
    }
    // Each page is read at the tier the page table records for it (#91).
    const LayerTable table = resolve(layer);
    device::attention_paged_causal(q, table.pages, table.tiers, may_be_at_,
                                   open_page(layer, attend_open_[layer]), keys,
                                   values, page_tokens_, k_bias, rope, out,
                                   seq_q, seq_k, heads, kv_heads, head_dim,
                                   mass, partials);
  }

} // namespace microinfer
