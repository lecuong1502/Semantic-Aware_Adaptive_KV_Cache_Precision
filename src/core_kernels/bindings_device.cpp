// The device surface: what the engine's forward pass calls from Python.
//
// Python sequences these and does no arithmetic (ADR-0002). Every operand is
// already on the device, so a call is a launch and nothing crosses the bus
// except token ids, positions and, at the end, logits.
//
// Every op is bounds-checked against its operands before launch. A kernel
// writing past an allocation corrupts whatever the driver put next to it, and
// fails, if at all, somewhere else entirely.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cuda_fp16.h>

#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "microinfer/check.h"
#include "microinfer/device_ops.h"
#include "microinfer/importance_scores.h"
#include "microinfer/kernels.h"
#include "microinfer/kv_pages.h"
#include "microinfer/rope_table.h"

namespace py = pybind11;

namespace
{

  using microinfer::DeviceIndex;
  using microinfer::DeviceTensor;

  // A run of fp16 elements inside a DeviceTensor: the whole of it, or a view.
  // It holds a reference to the tensor, so a view cannot outlive what it looks
  // into. The KV cache is written through views: each step's keys and values
  // land at an offset into one per-layer buffer.
  struct Span
  {
    py::object owner;
    __half *ptr;
    size_t elements;

    size_t count() const { return elements; }
  };

  Span whole(py::object tensor)
  {
    auto &t = tensor.cast<DeviceTensor &>();
    return Span{tensor, static_cast<__half *>(t.data()), t.numel()};
  }

  // Every operand's size is checked against what the operation will touch.
  // Span counts elements and DeviceIndex counts indices; both call it count.
  template <typename Operand>
  void need(const Operand &operand, size_t elements, const char *what)
  {
    if (operand.count() < elements)
    {
      throw std::invalid_argument(
          std::string(what) + " holds " + std::to_string(operand.count()) +
          ", and the operation needs " + std::to_string(elements));
    }
  }

  // Sizes arrive as Python ints and are multiplied as size_t, where a negative
  // one wraps to something enormous. That would fail `need`, but an offset
  // computed from it would not: it would wrap to a pointer anywhere. So every
  // row count and offset is checked for sign before it is used.
  void non_negative(int value, const char *what)
  {
    if (value < 0)
    {
      throw std::invalid_argument(std::string(what) +
                                  " must not be negative, "
                                  "got " +
                                  std::to_string(value));
    }
  }

  size_t product(int a, int b) { return static_cast<size_t>(a) * b; }
  size_t product(int a, int b, int c) { return product(a, b) * c; }

  // An attention launch's partials (#204), checked for room, or none.
  float *partials_for(microinfer::DeviceFloats *partials, int head_dim,
                      int seq_q)
  {
    if (partials == nullptr)
    {
      return nullptr;
    }
    const std::size_t floats =
        microinfer::device::attention_partials_floats(head_dim, seq_q == 1);
    if (partials->count() < floats)
    {
      throw std::invalid_argument(
          "attention's partials need " + std::to_string(floats) +
          " floats at head_dim " + std::to_string(head_dim) + "; got " +
          std::to_string(partials->count()));
    }
    return partials->data();
  }

  // fp32 logits need two fp16 slots each. The engine owns the storage, as
  // a DeviceTensor it sized, rather than this binding allocating it unseen:
  // every byte the engine takes appears in its footprint (Footprint.workspace).
  size_t scratch_elements(int rows, int vocab)
  {
    const size_t logits = product(rows, vocab) * sizeof(float);
    const size_t ids = static_cast<size_t>(rows) * sizeof(int32_t);
    return (logits + ids + sizeof(__half) - 1) / sizeof(__half);
  }

  float *logits_into(const Span &x, const Span &head, const Span &scratch,
                     int first_row, int rows, int hidden, int vocab)
  {
    non_negative(first_row, "first_row");
    non_negative(rows, "rows");
    need(x, product(first_row + rows, hidden), "x");
    need(head, product(vocab, hidden), "head");
    need(scratch, scratch_elements(rows, vocab), "scratch");
    float *out = reinterpret_cast<float *>(scratch.ptr);
    microinfer::device::linear_fp32_out(x.ptr + product(first_row, hidden),
                                        head.ptr, out, rows, hidden, vocab);
    return out;
  }

  // Rows [first_row, first_row + rows) of x through the (vocab, hidden) head,
  // as fp32 logits on the host.
  py::array_t<float> logits(const Span &x, const Span &head,
                            const Span &scratch, int first_row, int rows,
                            int hidden, int vocab)
  {
    py::array_t<float> out({rows, vocab});
    if (rows == 0)
    {
      return out;
    }
    float *host = out.mutable_data();
    {
      // Nothing below touches Python, and the copy waits for every kernel
      // before it: other threads run meanwhile (#51).
      py::gil_scoped_release release;
      const float *dev =
          logits_into(x, head, scratch, first_row, rows, hidden, vocab);
      microinfer::cuda_check(cudaMemcpy(host, dev,
                                        product(rows, vocab) * sizeof(float),
                                        cudaMemcpyDeviceToHost),
                             "cudaMemcpy logits device-to-host");
    }
    return out;
  }

  // The greedy choice for each row: logits and argmax on the device, so only
  // the chosen ids cross the bus.
  py::array_t<int32_t> greedy(const Span &x, const Span &head,
                              const Span &scratch, int first_row, int rows,
                              int hidden, int vocab)
  {
    py::array_t<int32_t> out(rows);
    if (rows == 0)
    {
      return out;
    }
    int32_t *host = out.mutable_data();
    {
      py::gil_scoped_release release; // as in logits
      const float *dev =
          logits_into(x, head, scratch, first_row, rows, hidden, vocab);
      int32_t *ids =
          reinterpret_cast<int32_t *>(reinterpret_cast<char *>(scratch.ptr) +
                                      product(rows, vocab) * sizeof(float));
      microinfer::device::argmax_rows(dev, rows, vocab, ids);
      microinfer::cuda_check(
          cudaMemcpy(host, ids, rows * sizeof(int32_t), cudaMemcpyDeviceToHost),
          "cudaMemcpy ids device-to-host");
    }
    // A row with no finite logit has no argmax: the kernel reports one past
    // the vocabulary. Handing that on as a token would put an id the model
    // does not have into the output, and embed would quietly read it as zero.
    const int32_t *chosen = out.data();
    for (int r = 0; r < rows; ++r)
    {
      if (chosen[r] >= vocab)
      {
        throw std::runtime_error(
            "row " + std::to_string(first_row + r) +
            " has no finite logit, so there is no greedy choice; the forward "
            "pass produced NaN or -inf throughout");
      }
    }
    return out;
  }

  // Frees a DeviceIndex without the GIL. cudaFree waits for every kernel
  // queued before it, and Python frees a step's token ids and positions as
  // the step ends, with the GIL held: through a whole prefill chunk's worth
  // of queued work, other Python threads would stop (#51).
  struct FreeWithoutGil
  {
    void operator()(DeviceIndex *index) const
    {
      if (PyGILState_Check())
      {
        py::gil_scoped_release release;
        delete index;
      }
      else
      {
        delete index;
      }
    }
  };
  using IndexHolder = std::unique_ptr<DeviceIndex, FreeWithoutGil>;

  // One value for each page of positions of a cache, (layers,
  // pages_per_layer), each from of(PageKey): the page table's arrays.
  template <typename T, typename Of>
  py::array_t<T> per_page(const microinfer::KVPages &c, Of of)
  {
    const int layers = c.layers();
    const int pages = c.pages_per_layer();
    py::array_t<T> out({layers, pages});
    auto view = out.template mutable_unchecked<2>();
    for (int l = 0; l < layers; ++l)
    {
      for (int i = 0; i < pages; ++i)
      {
        view(l, i) = of(microinfer::PageKey{l, i});
      }
    }
    return out;
  }

} // namespace

// Every call that launches device work releases the GIL (ADR-0012). A launch
// blocks when the device's queue is full, and a copy back to the host waits
// for every kernel before it: holding the GIL through either would stop every
// other Python thread for as long as a prefill chunk takes, the pressure
// monitor's and a status writer's among them. None of these calls touches a
// Python object while it runs, and none takes one by value: a Span holds its
// owner, and a Span parameter destroyed with the GIL released would drop that
// reference without it. Spans are taken by reference, and destroyed by the
// caller that loaded them, after the GIL is held again.
void bind_device(py::module_ &parent)
{
  auto m = parent.def_submodule(
      "device", "Kernels on device memory: the engine's forward pass. Python "
                "sequences these calls and does no arithmetic (ADR-0002).");

  py::class_<Span>(m, "Span", "A run of fp16 elements in a DeviceTensor.")
      .def(py::init(&whole), py::arg("tensor"))
      .def_property_readonly("count", &Span::count);
  py::implicitly_convertible<DeviceTensor, Span>();

  m.def(
      "view",
      [](py::object tensor, size_t offset, size_t count)
      {
        Span s = whole(tensor);
        if (offset > s.count() || count > s.count() - offset)
        {
          throw std::invalid_argument("view [" + std::to_string(offset) + ", " +
                                      std::to_string(offset + count) +
                                      ") of a tensor of " +
                                      std::to_string(s.count()) + " elements");
        }
        return Span{tensor, s.ptr + offset, count};
      },
      py::arg("tensor"), py::arg("offset"), py::arg("count"),
      "Elements [offset, offset + count) of a DeviceTensor.");

  m.def(
      "empty",
      [](size_t count) { return std::make_unique<DeviceTensor>(count); },
      py::arg("count"), "Uninitialised fp16 storage on the device.");

  using microinfer::DeviceFloats;
  py::class_<DeviceFloats>(m, "FloatTensor",
                           "fp32 on the device: the residual stream "
                           "(ADR-0010).")
      .def_property_readonly("numel", &DeviceFloats::count)
      .def_property_readonly("nbytes", &DeviceFloats::nbytes)
      .def("to_numpy",
           [](const DeviceFloats &t)
           {
             py::array_t<float> out(static_cast<py::ssize_t>(t.count()));
             t.download(out.mutable_data());
             return out;
           });
  m.def(
      "empty_f32",
      [](size_t count) { return std::make_unique<DeviceFloats>(count); },
      py::arg("count"), "Uninitialised fp32 storage on the device.");

  m.def(
      "upload_f32",
      [](py::array_t<float, py::array::c_style | py::array::forcecast> host)
      {
        const float *data = host.data();
        const auto count = static_cast<size_t>(host.size());
        py::gil_scoped_release release; // see the note above bind_device
        auto t = std::make_unique<DeviceFloats>(count);
        if (t->count() > 0)
        {
          microinfer::cuda_check(
              cudaMemcpy(t->data(), data, t->nbytes(), cudaMemcpyHostToDevice),
              "cudaMemcpy fp32 host-to-device");
        }
        return t;
      },
      py::arg("host"), "fp32 values to the device, unrounded.");

  m.def(
      "embed_f32",
      [](const DeviceIndex &ids, const Span &table, DeviceFloats &out,
         int hidden, int vocab)
      {
        const int count = static_cast<int>(ids.count());
        need(table, product(vocab, hidden), "table");
        need(out, product(count, hidden), "out");
        microinfer::device::embed_f32(ids.data(), table.ptr, out.data(), count,
                                      hidden, vocab);
      },
      py::call_guard<py::gil_scoped_release>(), py::arg("ids"),
      py::arg("table"), py::arg("out"), py::arg("hidden"), py::arg("vocab"),
      "The embedding gather, widened exactly to fp32.");

  m.def(
      "rmsnorm_f32",
      [](const DeviceFloats &x, const Span &weight, const Span &out, int rows,
         int hidden, float eps)
      {
        need(x, product(rows, hidden), "x");
        need(weight, hidden, "weight");
        need(out, product(rows, hidden), "out");
        microinfer::device::rmsnorm_f32(x.data(), weight.ptr, out.ptr, rows,
                                        hidden, eps);
      },
      py::call_guard<py::gil_scoped_release>(), py::arg("x"), py::arg("weight"),
      py::arg("out"), py::arg("rows"), py::arg("hidden"), py::arg("eps"),
      "RMSNorm of an fp32 input to fp16.");

  m.def(
      "linear_accumulate",
      [](const Span &x, const Span &weight, DeviceFloats &out, int rows,
         int in_features, int out_features)
      {
        need(x, product(rows, in_features), "x");
        need(weight, product(out_features, in_features), "weight");
        need(out, product(rows, out_features), "out");
        microinfer::device::linear_accumulate(x.ptr, weight.ptr, out.data(),
                                              rows, in_features, out_features);
      },
      py::call_guard<py::gil_scoped_release>(), py::arg("x"), py::arg("weight"),
      py::arg("out"), py::arg("rows"), py::arg("in_features"),
      py::arg("out_features"),
      "out += x @ weight.T in fp32: a projection added into the residual "
      "stream with no fp16 rounding (ADR-0010).");

  py::class_<DeviceIndex, IndexHolder>(m, "DeviceIndex", "int32 on the device.")
      .def_property_readonly("count", &DeviceIndex::count);
  m.def(
      "index",
      [](py::array_t<int32_t, py::array::c_style | py::array::forcecast> host)
      {
        // The copy waits for the kernels queued before it; `host` is held by
        // the caller throughout, so its data outlives the release.
        const int32_t *data = host.data();
        const auto count = static_cast<size_t>(host.size());
        py::gil_scoped_release release;
        return IndexHolder(new DeviceIndex(data, count));
      },
      py::arg("host"), "Upload int32 token ids or positions.");

  m.def(
      "embed",
      [](const DeviceIndex &ids, const Span &table, const Span &out, int hidden,
         int vocab)
      {
        const int count = static_cast<int>(ids.count());
        need(table, product(vocab, hidden), "table");
        need(out, product(count, hidden), "out");
        microinfer::device::embed(ids.data(), table.ptr, out.ptr, count, hidden,
                                  vocab);
      },
      py::call_guard<py::gil_scoped_release>(), py::arg("ids"),
      py::arg("table"), py::arg("out"), py::arg("hidden"), py::arg("vocab"));

  m.def(
      "rmsnorm",
      [](const Span &x, const Span &weight, const Span &out, int rows,
         int hidden, float eps)
      {
        need(x, product(rows, hidden), "x");
        need(weight, hidden, "weight");
        need(out, product(rows, hidden), "out");
        microinfer::device::rmsnorm(x.ptr, weight.ptr, out.ptr, rows, hidden,
                                    eps);
      },
      py::call_guard<py::gil_scoped_release>(), py::arg("x"), py::arg("weight"),
      py::arg("out"), py::arg("rows"), py::arg("hidden"), py::arg("eps"));

  m.def(
      "linear",
      [](const Span &x, const Span &weight, const std::optional<Span> &bias,
         const Span &out, int rows, int in_features, int out_features)
      {
        need(x, product(rows, in_features), "x");
        need(weight, product(out_features, in_features), "weight");
        if (bias)
        {
          need(*bias, out_features, "bias");
        }
        need(out, product(rows, out_features), "out");
        microinfer::device::linear(x.ptr, weight.ptr,
                                   bias ? bias->ptr : nullptr, out.ptr, rows,
                                   in_features, out_features);
      },
      py::call_guard<py::gil_scoped_release>(), py::arg("x"), py::arg("weight"),
      py::arg("bias"), py::arg("out"), py::arg("rows"), py::arg("in_features"),
      py::arg("out_features"));

  m.def(
      "rope",
      [](const Span &x, const DeviceIndex &positions, const Span &out, int seq,
         int heads, int head_dim, double theta,
         const microinfer::RopeScaling &scaling)
      {
        need(x, product(seq, heads, head_dim), "x");
        need(positions, seq, "positions");
        need(out, product(seq, heads, head_dim), "out");
        if (x.ptr == out.ptr)
        {
          // The kernel's operands are __restrict__.
          throw std::invalid_argument("rope cannot write over its input");
        }
        microinfer::device::rope(x.ptr, positions.data(), out.ptr, seq, heads,
                                 head_dim, theta, scaling);
      },
      py::call_guard<py::gil_scoped_release>(), py::arg("x"),
      py::arg("positions"), py::arg("out"), py::arg("seq"), py::arg("heads"),
      py::arg("head_dim"), py::arg("theta"),
      py::arg("scaling") = microinfer::RopeScaling{});

  m.def(
      "attention",
      [](const Span &q, const Span &k, const Span &v,
         const std::optional<Span> &k_bias, const microinfer::RopeTable *rope,
         const Span &out, int seq_q, int seq_k, int heads, int kv_heads,
         int head_dim, DeviceFloats *partials)
      {
        if (seq_q > seq_k)
        {
          throw std::invalid_argument("seq_q " + std::to_string(seq_q) +
                                      " exceeds seq_k " +
                                      std::to_string(seq_k));
        }
        need(q, product(seq_q, heads, head_dim), "q");
        need(k, product(seq_k, kv_heads, head_dim), "k");
        need(v, product(seq_k, kv_heads, head_dim), "v");
        if (k_bias)
        {
          need(*k_bias, product(kv_heads, head_dim), "k_bias");
        }
        need(out, product(seq_q, heads, head_dim), "out");
        microinfer::device::attention(
            q.ptr, k.ptr, v.ptr, k_bias ? k_bias->ptr : nullptr, rope, out.ptr,
            seq_q, seq_k, heads, kv_heads, head_dim,
            partials_for(partials, head_dim, seq_q));
      },
      py::call_guard<py::gil_scoped_release>(), py::arg("q"), py::arg("k"),
      py::arg("v"), py::arg("k_bias"), py::arg("rope"), py::arg("out"),
      py::arg("seq_q"), py::arg("seq_k"), py::arg("heads"), py::arg("kv_heads"),
      py::arg("head_dim"), py::arg("partials") = py::none(),
      "Keys may be stored without their bias, which k_bias then completes "
      "with cos and sin from `rope`, a RopeTable covering seq_k positions "
      "(ADR-0009). rope may be None when k_bias is. `partials`, a "
      "FloatTensor of attention_partials(head_dim), lets a long launch split "
      "its keys (#204); without it none does.");

  m.def("attention_partials", &microinfer::device::attention_partials_floats,
        py::arg("head_dim"), py::arg("one_query") = false,
        "The floats an attention launch's partials take, whatever its shape, "
        "or with one_query a decode step's (#204).");
  m.def("set_prefill_on_tensor_cores",
        &microinfer::device::set_prefill_on_tensor_cores, py::arg("allowed"),
        "Says whether launches of more than one query may run on the tensor "
        "cores (#213), as they do until told not; returns what was said "
        "before. For measurements that compare the two kernels.");
  m.def("attention_split", &microinfer::device::attention_split,
        py::arg("seq_q"), py::arg("seq_k"), py::arg("heads"),
        py::arg("kv_heads"), py::arg("head_dim"), py::arg("page_tokens") = 0,
        "(runs, keys a run): how a launch given partials splits its keys "
        "(#204). One run is no split. With page_tokens, as a causal paged "
        "launch over pages of that size does.");

  py::class_<microinfer::RopeTable>(
      m, "RopeTable",
      "cos and sin of every RoPE angle per position, fp32 on the device, "
      "formed once in fp64 and read by every layer's attention (ADR-0009, "
      "note from #14).")
      .def(py::init<int, double, microinfer::RopeScaling>(),
           py::arg("head_dim"), py::arg("theta"),
           py::arg("scaling") = microinfer::RopeScaling{})
      .def("cover", &microinfer::RopeTable::cover,
           py::call_guard<py::gil_scoped_release>(), py::arg("positions"),
           "Make positions [0, positions) present, growing if needed.")
      .def_property_readonly("positions", &microinfer::RopeTable::positions)
      .def_property_readonly("nbytes", &microinfer::RopeTable::nbytes)
      .def(
          "to_numpy",
          [](const microinfer::RopeTable &t)
          {
            const int half = t.head_dim() / 2;
            py::array_t<float> out({t.positions(), half, 2});
            if (t.positions() > 0)
            {
              microinfer::cuda_check(cudaMemcpy(out.mutable_data(), t.data(),
                                                t.nbytes(),
                                                cudaMemcpyDeviceToHost),
                                     "cudaMemcpy rope table device-to-host");
            }
            return out;
          },
          "(positions, head_dim / 2, 2): {cos, sin} per position and "
          "frequency. For tests.");

  m.def(
      "add",
      [](const Span &a, const Span &b, const Span &out, size_t count)
      {
        need(a, count, "a");
        need(b, count, "b");
        need(out, count, "out");
        microinfer::device::add(a.ptr, b.ptr, out.ptr, count);
      },
      py::call_guard<py::gil_scoped_release>(), py::arg("a"), py::arg("b"),
      py::arg("out"), py::arg("count"), "out = a + b; out may be a or b.");

  m.def(
      "swiglu",
      [](const Span &gate, const Span &up, const Span &out, size_t count)
      {
        need(gate, count, "gate");
        need(up, count, "up");
        need(out, count, "out");
        if (out.ptr == gate.ptr || out.ptr == up.ptr)
        {
          // The kernel's operands are __restrict__.
          throw std::invalid_argument("swiglu cannot write over its input");
        }
        microinfer::device::swiglu(gate.ptr, up.ptr, out.ptr, count);
      },
      py::call_guard<py::gil_scoped_release>(), py::arg("gate"), py::arg("up"),
      py::arg("out"), py::arg("count"));

  m.def(
      "copy",
      [](const Span &source, const Span &target, size_t count)
      {
        need(source, count, "source");
        need(target, count, "target");
        microinfer::cuda_check(cudaMemcpy(target.ptr, source.ptr,
                                          count * sizeof(__half),
                                          cudaMemcpyDeviceToDevice),
                               "cudaMemcpy device-to-device");
      },
      py::call_guard<py::gil_scoped_release>(), py::arg("source"),
      py::arg("target"), py::arg("count"),
      "Copy count fp16 elements, device to device.");

  m.attr("page_tokens") = microinfer::kPageTokens;

  py::enum_<microinfer::Halves>(
      m, "Halves",
      "Which halves of a page a quantised tier quantises. Keys and Values are "
      "a diagnostic: pages stored at FP16, one half replaced by the tier's "
      "round trip when sealed (#18).")
      .value("Both", microinfer::Halves::Both)
      .value("Keys", microinfer::Halves::Keys)
      .value("Values", microinfer::Halves::Values);

  using microinfer::ImportanceScores;
  py::class_<ImportanceScores>(
      m, "ImportanceScores",
      "The importance score of every (layer, page) (#99): an EWMA of each "
      "page's attention mass, averaged over the query heads, folded in on "
      "the device every decode step. NaN where a page has never been "
      "observed. Copied to the host only by download().")
      .def(py::init<int, int, float>(), py::arg("layers"), py::arg("max_pages"),
           py::arg("alpha") = ImportanceScores::kDefaultAlpha)
      .def(
          "fold",
          [](ImportanceScores &s, int layer, const DeviceFloats &mass,
             int heads, int pages)
          {
            if (heads > 0 && pages > 0 &&
                mass.count() < static_cast<std::size_t>(heads) * pages)
            {
              throw std::invalid_argument(
                  "the mass of " + std::to_string(heads) + " heads over " +
                  std::to_string(pages) + " pages needs " +
                  std::to_string(static_cast<std::size_t>(heads) * pages) +
                  " floats; got " + std::to_string(mass.count()));
            }
            s.fold(layer, mass.data(), heads, pages);
          },
          py::call_guard<py::gil_scoped_release>(), py::arg("layer"),
          py::arg("mass"), py::arg("heads"), py::arg("pages"),
          "Fold one decode step's masses for `layer`, (heads, pages) fp32 on "
          "the device. Copies nothing to the host.")
      .def(
          "download",
          [](ImportanceScores &s)
          {
            std::vector<float> host;
            {
              py::gil_scoped_release release;
              host = s.download();
            }
            py::array_t<float> out({s.layers(), s.max_pages()});
            std::memcpy(out.mutable_data(), host.data(),
                        host.size() * sizeof(float));
            return out;
          },
          "Every layer's scores, (layers, max_pages): the one copy to the "
          "host.")
      .def(
          "upload",
          [](ImportanceScores &s,
             py::array_t<float, py::array::c_style | py::array::forcecast> host)
          {
            if (host.ndim() != 2)
            {
              throw std::invalid_argument(
                  "scores to put back are (layers, max_pages); got " +
                  std::to_string(host.ndim()) + " dimensions");
            }
            const int layers = static_cast<int>(host.shape(0));
            const int pages = static_cast<int>(host.shape(1));
            py::gil_scoped_release release;
            s.upload(host.data(), layers, pages);
          },
          py::arg("host"),
          "Put back scores download() gave, (layers, max_pages) float32: a "
          "conversation started from a snapshot (#172).")
      .def_property_readonly("alpha", &ImportanceScores::alpha)
      .def_property_readonly("layers", &ImportanceScores::layers)
      .def_property_readonly("max_pages", &ImportanceScores::max_pages)
      .def_property_readonly("downloads", &ImportanceScores::downloads)
      .def_property_readonly("nbytes", &ImportanceScores::nbytes)
      .attr("default_alpha") = ImportanceScores::kDefaultAlpha;

  using microinfer::ShadowStore;
  py::class_<ShadowStore>(
      m, "ShadowStore",
      "FP16 shadows in pinned host memory (#94): a page's bytes, copied "
      "once, kept until the store goes. KVPages holds one; this binding is "
      "for tests.")
      .def(py::init<std::size_t>(), py::arg("page_bytes"))
      .def(
          "take",
          [](ShadowStore &s, int layer, int page, py::object tensor)
          {
            const Span from = whole(tensor);
            need(from, s.page_bytes() / sizeof(__half), "a page's bytes");
            s.take({layer, page}, from.ptr);
          },
          py::arg("layer"), py::arg("page"), py::arg("tensor"),
          "Copy the first page_bytes of a device tensor to a new shadow for "
          "(layer, page); an error if it has one.")
      .def(
          "contains", [](const ShadowStore &s, int layer, int page)
          { return s.contains({layer, page}); }, py::arg("layer"),
          py::arg("page"))
      .def(
          "shadow",
          [](const ShadowStore &s, int layer, int page)
          {
            const std::uint8_t *bytes = s.shadow({layer, page});
            py::array_t<std::uint8_t> out(
                static_cast<py::ssize_t>(s.page_bytes()));
            std::memcpy(out.mutable_data(), bytes, s.page_bytes());
            return out;
          },
          py::arg("layer"), py::arg("page"))
      .def_property_readonly("count", &ShadowStore::count)
      .def_property_readonly("bytes", &ShadowStore::bytes)
      .attr("allocation_bytes") = ShadowStore::kAllocationBytes;

  using microinfer::KVPages;
  py::class_<KVPages>(
      m, "KVPages",
      "The engine's KV cache on pages (#14): page i of layer l holds positions "
      "[i*P, (i+1)*P), keys then values. Pages come from a PagedKVCache as the "
      "sequence grows, and every launch resolves the page table afresh, so "
      "the allocator may move pages between launches (ADR-0007).\n"
      "At a quantised tier (#18, ADR-0011) a page is allocated at that tier "
      "and sealed once, when full; until then its positions are in one of "
      "the layer's two FP16 open pages, (layer, p) for p in open_pages. A "
      "page changes tier only by downgrade(), and attention reads a query's "
      "own page at FP16.")
      .def(py::init<microinfer::PagedKVCache &, int, int, int, int,
                    microinfer::Tier, microinfer::Halves, microinfer::TierMap,
                    bool>(),
           py::arg("allocator"), py::arg("layers"), py::arg("page_tokens"),
           py::arg("kv_heads"), py::arg("head_dim"), py::arg("tier"),
           py::arg("halves") = microinfer::Halves::Both,
           py::arg("tier_map") = microinfer::TierMap{},
           py::arg("always_seal") = false, py::keep_alive<1, 2>(),
           "The allocator's page size at the tier the pages are stored at must "
           "be a page's there: page_bytes(page_tokens, kv_heads * head_dim) at "
           "FP16, else quantised_page_layout(...)['page_bytes']. The pages are "
           "stored at `tier`, or at FP16 under a diagnostic `halves`; at a "
           "quantised tier the FP16 pages also hold the open pages. "
           "`tier_map[l][i]`, if given, is the tier page i of layer l is born "
           "at, `tier` beyond a layer's row. A cache with any page born at a "
           "quantised tier seals every page, an FP16 one by copying its rows "
           "(ADR-0011, as amended by #90). `always_seal` makes the cache seal "
           "however its pages are born, so that they can be downgraded (#93).")
      .def("reserve", &KVPages::reserve,
           py::call_guard<py::gil_scoped_release>(), py::arg("tokens"),
           "Pages for positions [0, tokens) in every layer, allocating only "
           "those not yet held.")
      .def(
          "store",
          [](KVPages &c, int layer, const Span &keys, const Span &values,
             int start, int n)
          {
            non_negative(n, "n");
            need(keys, n * c.kv_width(), "keys");
            need(values, n * c.kv_width(), "values");
            c.store(layer, keys.ptr, values.ptr, start, n);
          },
          py::call_guard<py::gil_scoped_release>(), py::arg("layer"),
          py::arg("keys"), py::arg("values"), py::arg("start"), py::arg("n"))
      .def(
          "attention",
          [](KVPages &c, int layer, const Span &q,
             const std::optional<Span> &k_bias,
             const microinfer::RopeTable *rope, const Span &out, int seq_q,
             int seq_k, int heads, int kv_heads, int head_dim,
             const std::optional<Span> &keys, const std::optional<Span> &values,
             DeviceFloats *mass, DeviceFloats *partials)
          {
            if (seq_q > seq_k)
            {
              throw std::invalid_argument("seq_q " + std::to_string(seq_q) +
                                          " exceeds seq_k " +
                                          std::to_string(seq_k));
            }
            non_negative(seq_q, "seq_q");
            need(q, product(seq_q, heads, head_dim), "q");
            need(out, product(seq_q, heads, head_dim), "out");
            if (k_bias)
            {
              need(*k_bias, product(kv_heads, head_dim), "k_bias");
            }
            if (keys)
            {
              need(*keys, product(seq_q, kv_heads, head_dim), "keys");
            }
            if (values)
            {
              need(*values, product(seq_q, kv_heads, head_dim), "values");
            }
            if (mass != nullptr)
            {
              const std::size_t pages =
                  (static_cast<std::size_t>(seq_k) + c.page_tokens() - 1) /
                  c.page_tokens();
              if (mass->count() < pages * heads)
              {
                throw std::invalid_argument(
                    "the per-page attention mass needs " +
                    std::to_string(pages * heads) +
                    " floats, (heads, pages); "
                    "got " +
                    std::to_string(mass->count()));
              }
            }
            c.attention(layer, q.ptr, k_bias ? k_bias->ptr : nullptr, rope,
                        out.ptr, seq_q, seq_k, heads, kv_heads, head_dim,
                        keys ? keys->ptr : nullptr,
                        values ? values->ptr : nullptr,
                        mass != nullptr ? mass->data() : nullptr,
                        partials_for(partials, head_dim, seq_q));
          },
          py::call_guard<py::gil_scoped_release>(), py::arg("layer"),
          py::arg("q"), py::arg("k_bias"), py::arg("rope"), py::arg("out"),
          py::arg("seq_q"), py::arg("seq_k"), py::arg("heads"),
          py::arg("kv_heads"), py::arg("head_dim"),
          py::arg("keys") = py::none(), py::arg("values") = py::none(),
          py::arg("mass") = py::none(), py::arg("partials") = py::none(),
          "At a quantised tier, keys and values are the rows the queries "
          "stored, from which each query reads its own page. `mass`, an fp32 "
          "tensor of (heads, pages), receives a decode step's per-page "
          "attention mass (#98). `partials` as device.attention's (#204).")
      .def(
          "page_tier", [](const KVPages &c, int layer, int page)
          { return c.page_tier({layer, page}); }, py::arg("layer"),
          py::arg("page"),
          "The tier the page table records for the page; the open pages are "
          "(layer, p) for p in open_pages.")
      .def(
          "has_shadow", [](const KVPages &c, int layer, int page)
          { return c.shadows().contains({layer, page}); }, py::arg("layer"),
          py::arg("page"), "Whether the page has an FP16 shadow (#94).")
      .def(
          "shadow",
          [](const KVPages &c, int layer, int page)
          {
            const std::uint8_t *bytes = c.shadows().shadow({layer, page});
            const auto n = static_cast<py::ssize_t>(c.shadows().page_bytes());
            py::array_t<std::uint8_t> out(n);
            std::memcpy(out.mutable_data(), bytes, static_cast<std::size_t>(n));
            return out;
          },
          py::arg("layer"), py::arg("page"),
          "A copy of the page's FP16 shadow, as uint8; PageNotFound if it has "
          "none.")
      .def_property_readonly(
          "shadow_count", [](const KVPages &c) { return c.shadows().count(); },
          "How many pages have an FP16 shadow.")
      .def_property_readonly(
          "shadow_bytes", [](const KVPages &c) { return c.shadows().bytes(); },
          "The pinned host memory the shadows hold, in whole allocations.")
      .def_property_readonly("page_tokens", &KVPages::page_tokens)
      .def_property_readonly("pages_per_layer", &KVPages::pages_per_layer)
      .def_property_readonly("layers", &KVPages::layers)
      .def(
          "shadowed",
          [](const KVPages &c)
          {
            py::array_t<bool> out({c.layers(), c.pages_per_layer()});
            c.shadowed_into(out.mutable_data());
            return out;
          },
          "Whether each page of positions holds an FP16 shadow, (layers, "
          "pages_per_layer): the pages an upgrade plan may restore (#106). An "
          "evicted page's is left unread, and it holds none (#160), as is an "
          "offloaded one's (#217).")
      .def(
          "spill",
          [](const KVPages &c, int layer, int n)
          {
            non_negative(n, "n");
            const std::vector<py::ssize_t> shape{
                n, static_cast<py::ssize_t>(c.kv_width())};
            py::array keys(py::dtype("float16"), shape);
            py::array values(py::dtype("float16"), shape);
            auto *k = static_cast<__half *>(keys.mutable_data());
            auto *v = static_cast<__half *>(values.mutable_data());
            {
              py::gil_scoped_release release;
              c.spill(layer, n, k, v);
            }
            return py::make_tuple(keys, values);
          },
          py::arg("layer"), py::arg("n"),
          "Positions [0, n) of the layer's keys and values, (n, kv_width) "
          "float16 each, copied to the host as stored: R2's spill (#218). A "
          "cache that does not seal, every page at FP16.")
      .def(
          "evicted",
          [](const KVPages &c)
          {
            return per_page<bool>(c, [&](microinfer::PageKey key)
                                  { return c.evicted(key); });
          },
          "Whether each page of positions has been evicted, (layers, "
          "pages_per_layer) (#160).")
      .def(
          "offloaded",
          [](const KVPages &c)
          {
            return per_page<bool>(c, [&](microinfer::PageKey key)
                                  { return c.offloaded(key); });
          },
          "Whether each page of positions has been offloaded, (layers, "
          "pages_per_layer) (#217).")
      .def(
          "page_tiers",
          [](const KVPages &c)
          {
            py::array_t<std::int8_t> out({c.layers(), c.pages_per_layer()});
            c.tiers_into(out.mutable_data());
            return out;
          },
          "Every page of positions' tier, (layers, pages_per_layer), as the "
          "page table records it: one call, for a plan (#105). An evicted "
          "page, which the table no longer holds, is evicted_tier, one past "
          "the lowest tier (#160), and an offloaded one offloaded_tier, one "
          "past that (#217).")
      .def_property_readonly("capacity_tokens", &KVPages::capacity_tokens)
      .def_property_readonly("page_bytes", &KVPages::page_bytes)
      .def_property_readonly("kv_width", &KVPages::kv_width)
      .def_property_readonly("tier", &KVPages::tier)
      .def_property_readonly("halves", &KVPages::halves)
      .def_property_readonly("storage_tier", &KVPages::storage_tier)
      .def("downgrade", &KVPages::downgrade,
           py::call_guard<py::gil_scoped_release>(), py::arg("layer"),
           py::arg("page"), py::arg("target"),
           "Move a page of positions sealed at FP16 to the lower tier "
           "`target` at runtime (#93): allocated there, quantised from FP16 "
           "(the page itself while it is FP16, its shadow once below, #95), "
           "put in its place in the page table, and the old page freed, its "
           "tier's tail moving into the slot (ADR-0007). If the allocation "
           "fails, the cache is as it was.")
      .def(
          "move_pages",
          [](KVPages &c,
             const std::vector<std::tuple<int, int, microinfer::Tier>> &moves)
          {
            std::vector<KVPages::PageMove> batch;
            batch.reserve(moves.size());
            for (const auto &[layer, page, target] : moves)
            {
              batch.push_back({{layer, page}, target});
            }
            py::gil_scoped_release release;
            c.move_pages(batch);
          },
          py::arg("moves"),
          "Move every (layer, page, tier) of `moves` to its tier at once "
          "(#205), down or up, each as downgrade() or upgrade() would alone, "
          "to the bit. Every new page is allocated first, so that if one "
          "cannot be, the cache is as it was. A batch names a page once.")
      .def_property_readonly(
          "last_batch",
          [](const KVPages &c) -> py::object
          {
            const auto &last = c.last_batch();
            if (!last)
            {
              return py::none();
            }
            py::dict d;
            d["moves"] = last->moves;
            d["shadows_taken"] = last->shadows_taken;
            d["seconds"] = last->seconds;
            return std::move(d);
          },
          "What the last move_pages took (#205), or None: its moves, the "
          "shadows it took, and its wall time in seconds.")
      .def("evict", &KVPages::evict, py::call_guard<py::gil_scoped_release>(),
           py::arg("layer"), py::arg("page"),
           "Drop a sealed page of positions for good (#160): freed, its "
           "memory back to the driver, and attended to by no query again.")
      .def("offload", &KVPages::offload,
           py::call_guard<py::gil_scoped_release>(), py::arg("layer"),
           py::arg("page"),
           "Release a sealed page of positions from the device (#217): "
           "freed, its memory back to the driver, and read from then on at "
           "FP16 from its shadow in pinned host memory, over PCIe, taken now "
           "if a downgrade has not taken it. Nothing is lost, and nothing "
           "moves it again.")
      .def(
          "offload_pages",
          [](KVPages &c, const std::vector<std::pair<int, int>> &pages)
          {
            std::vector<microinfer::PageKey> keys;
            keys.reserve(pages.size());
            for (const auto &[layer, page] : pages)
            {
              keys.push_back({layer, page});
            }
            py::gil_scoped_release release;
            c.offload_pages(keys);
          },
          py::arg("pages"),
          "Offload every (layer, page) of `pages`, as offload does, the "
          "pinned memory for the shadows they lack reserved at once. Refused "
          "before anything changes: a page named twice, or one offload "
          "refuses.")
      .def("mask", &KVPages::mask, py::arg("layer"), py::arg("page"),
           "Keep a sealed page of positions, and let no query attend to it: "
           "the reference an eviction is measured against (#160).")
      .def("upgrade", &KVPages::upgrade,
           py::call_guard<py::gil_scoped_release>(), py::arg("layer"),
           py::arg("page"), py::arg("target"),
           "Move a downgraded page back up to the higher tier `target` from "
           "its shadow (#96): to FP16, exactly its bytes before its first "
           "downgrade; to a quantised tier, quantise_page of the shadow "
           "there. The shadow is kept. If an allocation fails, the cache is "
           "as it was.")
      .def_property_readonly(
          "last_move",
          [](const KVPages &c) -> py::object
          {
            const auto &last = c.last_move();
            if (!last)
            {
              return py::none();
            }
            py::dict d;
            d["layer"] = last->key.layer;
            d["page"] = last->key.page_index;
            d["from_tier"] = last->from_tier;
            d["to_tier"] = last->to_tier;
            d["from_bytes"] = last->from_bytes;
            d["to_bytes"] = last->to_bytes;
            d["seconds"] = last->seconds;
            d["shadow_seconds"] = last->shadow_seconds;
            return std::move(d);
          },
          "What the last downgrade or upgrade took (#97), or None: its page, "
          "tiers and bytes at each, and its wall time in seconds, of which "
          "shadow_seconds is the shadow copy.")
      .def_static("seals_for", &KVPages::seals_for, py::arg("tier"),
                  py::arg("tier_map") = microinfer::TierMap{},
                  py::arg("always_seal") = false,
                  "Whether a cache at `tier`, built from `tier_map`, seals "
                  "(ADR-0011, as amended by #90 and #93): at a quantised tier, "
                  "when the map names a tier but `tier`, or with "
                  "`always_seal`. A cache's `seals` is this.")
      .def_property_readonly("seals", &KVPages::seals)
      .def_property_readonly("born_at_one_tier", &KVPages::born_at_one_tier)
      .def("birth_tier", &KVPages::birth_tier, py::arg("layer"),
           py::arg("page"));

  m.attr("open_pages") =
      py::make_tuple(microinfer::kOpenPages[0], microinfer::kOpenPages[1]);
  m.attr("staging_page") = microinfer::kStagingPage;
  m.attr("shadow_upload_page") = microinfer::kShadowUploadPage;
  // What page_tiers gives an evicted page (#160): controller.EVICTED.
  m.attr("evicted_tier") = microinfer::kTierCount;
  // And an offloaded page (#217): controller.OFFLOADED.
  m.attr("offloaded_tier") = microinfer::kOffloadedPlace;

  m.def("page_bytes", &KVPages::page_bytes_for, py::arg("page_tokens"),
        py::arg("kv_width"),
        "Bytes in one page: page_tokens rows of keys, then as many of values, "
        "kv_width fp16 elements each.");

  m.def("scratch_elements", &scratch_elements, py::arg("rows"),
        py::arg("vocab"),
        "fp16 elements of scratch that logits or greedy need for `rows` rows.");

  m.def("logits", &logits, py::arg("x"), py::arg("head"), py::arg("scratch"),
        py::arg("first_row"), py::arg("rows"), py::arg("hidden"),
        py::arg("vocab"),
        "fp32 logits for rows [first_row, first_row + rows) of x, to the "
        "host.");

  m.def("greedy", &greedy, py::arg("x"), py::arg("head"), py::arg("scratch"),
        py::arg("first_row"), py::arg("rows"), py::arg("hidden"),
        py::arg("vocab"),
        "The argmax token of each row's logits, computed on the device.");
}
