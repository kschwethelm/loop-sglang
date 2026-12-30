// Schedules the loop steps of CDB decoding on its own thread. It plans one
// stage at a time in the order of CDBScheduler.get_next_batch_to_run(): a coda
// for the exited tokens, then prefills, which Python launches, and then a core
// step.
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <tvm/ffi/function.h>

// The CUDA driver API. PyTorch's wrappers would need the GIL and its allocator.
extern "C" {
int cuCtxGetCurrent(void **ctx);
int cuCtxSetCurrent(void *ctx);
int cuMemcpyHtoDAsync_v2(uint64_t dst, const void *src, size_t size,
                         void *stream);
int cuMemcpyDtoHAsync_v2(void *dst, uint64_t src, size_t size, void *stream);
int cuGraphLaunch(void *graph, void *stream);
int cuStreamWriteValue32_v2(void *stream, uint64_t dst, uint32_t value,
                            unsigned flags);
int cuStreamQuery(void *stream);
}

namespace {

constexpr int kNotReady = 600; // CUDA_ERROR_NOT_READY

void check(int code, const char *call) {
  if (code)
    throw std::runtime_error(std::string(call) + " failed with CUDA error " +
                             std::to_string(code));
}

// The structs below consist of int64 fields, so that Python passes them as
// arrays. Their field order matches model_executor/loop_scheduler.py.

struct Graphs {
  int64_t batch_size, core, coda, sampling_coda;
};

// Stages that can be in flight, each with its own host buffers.
constexpr uint32_t kSlots = 4;
enum Stage { kCore, kCoda };
// State slot, sequence length, depth, request row, whether a successor follows,
// the index of its new KV page or -1, and a random number below 2^31,
// or -1 for greedy decoding.
constexpr int64_t kInputFields = 7;

struct Config {
  int64_t stream;
  int64_t inputs_host;  // int32 [kSlots][kInputFields][max_batch_size]
  int64_t inputs;       // int32 [stage][kInputFields][max_batch_size]
  int64_t outputs_host; // int32 [kSlots][max_batch_size]
  int64_t outputs;      // int32 exit signals or next tokens [max_batch_size]
  int64_t stage_done;   // uint32 on the host, the last completed stage
  int64_t max_batch_size, padding_slot, padding_row;
  int64_t loop_steps, min_coda_batch_size;
  int64_t lookahead; // whether exits take one more step after their signal
  int64_t page_size, seed;
  int64_t graphs, num_graphs; // const Graphs *, in ascending batch size
};

// One token in flight.
struct Token {
  int64_t uid;     // of its request
  int64_t row;     // of its request in the page table and the state pool
  int64_t seq_len; // up to and including this token
  int64_t depth;   // completed loop steps
  int64_t
      remaining; // tokens to generate, starting with the successor of this one
  int64_t capacity;       // tokens with allocated KV
  int64_t replay_depth;   // const uint8_t *, recorded exit depth or null
  int64_t exit_requested; // whether it exits after its next step
  int64_t in_coda;        // whether it has exited and waits for the coda
  int64_t samples;        // whether its successor is sampled

  bool has_successor() const { return remaining > 1; }
  bool needs_page() const { return has_successor() && seq_len >= capacity; }
  bool same_as(const Token &other) const {
    return uid == other.uid && seq_len == other.seq_len;
  }
  Token successor() const {
    Token next = *this;
    next.seq_len++, next.remaining--, next.depth = 0;
    next.exit_requested = next.in_coda = false;
    if (next.replay_depth)
      next.replay_depth++;
    return next;
  }
};

struct Result {
  int64_t uid, next_token, depth;
};

// A launched stage, with its tokens after a core step.
struct Launched {
  uint32_t id;
  std::vector<Token> tokens;
};

// Python runs the scheduler while it holds a turn.
enum Turn : int64_t { kNone, kAdmit, kPages };

class LoopScheduler {
public:
  explicit LoopScheduler(const Config &config)
      : config_(config), stream_(reinterpret_cast<void *>(config.stream)),
        random_(config.seed) {
    const auto *graphs = reinterpret_cast<const Graphs *>(config.graphs);
    graphs_.assign(graphs, graphs + config.num_graphs);
    check(cuCtxGetCurrent(&context_), "cuCtxGetCurrent");
    thread_ = std::thread([this] { run(); });
  }

  ~LoopScheduler() {
    pause_ = true;
    {
      std::lock_guard lock(mutex_);
      quit_ = true;
    }
    changed_.notify_all();
    thread_.join();
  }

  // Takes over the tokens until pause() or until no stage can follow, and
  // returns after the first launch. Python then processes the results of the
  // stage before.
  void start(const Token *tokens, int64_t n) {
    core_.clear(), coda_.clear();
    add(tokens, n);
    dropped_.clear();
    admit_ = pause_ = false;
    pending_ = 1;
    const uint32_t stage = last_stage_;
    {
      std::lock_guard lock(mutex_);
      running_ = true;
    }
    changed_.notify_all();
    wait_for_launch(stage);
  }

  // Returns after the stages in flight, whose results are left to poll().
  void pause() {
    pause_ = true;
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [this] { return !running_; });
    if (error_)
      std::rethrow_exception(error_);
  }

  bool running() {
    std::lock_guard lock(mutex_);
    if (error_)
      std::rethrow_exception(error_);
    return running_;
  }

  // Writes the results of the oldest unread coda batch.
  int64_t poll(Result *out) {
    std::lock_guard lock(mutex_);
    if (results_.empty())
      return 0;
    const int64_t n = results_.front().size();
    std::copy_n(results_.front().begin(), n, out);
    results_.pop_front();
    return n;
  }

  // The next plan waits until Python has processed all results before it, so
  // that finished requests free their resources as early as in Python.
  void ack() { pending_--; }
  // Removes the tokens of a finished request. Requires a later ack().
  void drop(int64_t uid) { dropped_.push_back(uid); }
  // Requests a turn before the next core step.
  void request_turn() { admit_ = true; }
  int64_t turn() const { return turn_; }

  // The functions below require a turn or a scheduler that is not running.

  void add(const Token *tokens, int64_t n) {
    for (; n > 0; --n, ++tokens)
      (tokens->in_coda ? coda_ : core_).push_back(*tokens);
  }
  // Lends pages, which successors take in order.
  void lend(int64_t num_pages) { num_pages_ = num_pages, used_pages_ = 0; }
  // Ends the loan and returns how many pages were used.
  int64_t return_pages() {
    num_pages_ = 0;
    return std::exchange(used_pages_, 0);
  }
  int64_t needed_pages() const {
    return std::count_if(coda_.begin(), coda_.end(),
                         [](const Token &t) { return t.needs_page(); });
  }
  // Writes the tokens whose results have not been published.
  int64_t unpublished(Token *out) const {
    if (!last_coda_)
      return 0;
    std::copy(last_coda_->tokens.begin(), last_coda_->tokens.end(), out);
    return last_coda_->tokens.size();
  }
  // Waits for the last coda and publishes its results.
  void publish() {
    if (!last_coda_)
      return;
    const Launched coda = *std::exchange(last_coda_, std::nullopt);
    const int32_t *next_tokens = wait(coda.id);
    std::vector<Result> results;
    for (size_t i = 0; i < coda.tokens.size(); ++i)
      results.push_back(
          {coda.tokens[i].uid, next_tokens[i], coda.tokens[i].depth});
    std::lock_guard lock(mutex_);
    results_.push_back(std::move(results));
    pending_++;
  }
  // Returns the turn, and returns after the next launch. Requires an ack() for
  // the results that Python has not processed yet, like those of its last
  // prefill.
  void end_turn() {
    apply_drops();
    pending_++;
    const uint32_t stage = last_stage_;
    turn_ = kNone;
    wait_for_launch(stage);
  }
  int64_t tokens(Token *out) {
    out = std::copy(core_.begin(), core_.end(), out);
    std::copy(coda_.begin(), coda_.end(), out);
    return core_.size() + coda_.size();
  }

private:
  void run() {
    cuCtxSetCurrent(context_);
    std::unique_lock lock(mutex_);
    for (;;) {
      changed_.wait(lock, [this] { return running_ || quit_; });
      if (quit_)
        return;
      lock.unlock();
      std::exception_ptr error;
      try {
        while (run_stage() && wait_for_python()) {
        }
        publish();
        if (last_core_)
          consume(*std::exchange(last_core_, std::nullopt));
      } catch (...) {
        error = std::current_exception();
        last_core_.reset(), last_coda_.reset();
      }
      lock.lock();
      turn_ = kNone;
      error_ = error;
      running_ = false;
      changed_.notify_all();
    }
  }

  // Launches the next stage or gives Python a turn. Returns false if Python has
  // to take over.
  bool run_stage() {
    const bool coda_due =
        !coda_.empty() && int64_t(coda_.size()) >= config_.min_coda_batch_size;
    if (!coda_due && admit_.exchange(false) && !give_turn(kAdmit))
      return false;
    if (!coda_due && !core_.empty()) {
      launch_core();
      return true;
    }
    if (coda_.empty())
      return false;
    while (used_pages_ + needed_pages() > num_pages_)
      if (!give_turn(kPages))
        return false;
    launch_coda();
    return true;
  }

  // Waits until Python has processed all results. Returns false on pause().
  bool wait_for_python() {
    while (pending_ != 0 && !pause_)
      std::this_thread::yield();
    if (pause_)
      return false;
    apply_drops();
    return true;
  }

  // Lets Python order its work on the GPU after a stage that follows its own.
  void wait_for_launch(uint32_t stage) {
    while (last_stage_ == stage && turn_ == kNone && running())
      std::this_thread::yield();
  }

  void apply_drops() {
    for (const int64_t uid : dropped_)
      for (auto *tokens : {&core_, &coda_})
        std::erase_if(*tokens, [&](const Token &t) { return t.uid == uid; });
    dropped_.clear();
  }

  bool give_turn(Turn turn) {
    turn_ = turn;
    while (turn_ != kNone && !pause_)
      std::this_thread::yield();
    return !pause_;
  }

  void launch_coda() {
    Launched coda{0, std::exchange(coda_, {})};
    std::vector<int64_t> pages;
    for (Token &token : coda.tokens) {
      pages.push_back(token.needs_page() ? used_pages_++ : -1);
      // Its successor joins the next core step, before EOS is known.
      if (token.has_successor()) {
        core_.push_back(token.successor());
        if (pages.back() >= 0)
          core_.back().capacity += config_.page_size;
      }
    }
    coda.id = launch(kCoda, coda.tokens, pages);
    last_coda_ = std::move(coda);
  }

  void launch_core() {
    Launched core{launch(kCore, core_, {}), {}};
    for (Token &token : core_)
      token.depth++;
    core.tokens = core_;
    // Python processes the last coda while this step runs.
    publish();
    std::optional<Launched> signaled = std::move(core);
    if (config_.lookahead)
      std::swap(signaled, last_core_);
    if (signaled)
      consume(*signaled);
    for (Token &token : core_) {
      token.in_coda = token.exit_requested || token.depth >= config_.loop_steps;
      if (token.in_coda)
        coda_.push_back(token);
    }
    std::erase_if(core_, [](const Token &t) { return t.in_coda; });
  }

  // Waits for the exit signals of a core step and marks the exiting tokens.
  void consume(const Launched &core) {
    const int32_t *exit_signals = wait(core.id);
    // core_ has the order of the step, may lack some of its tokens, and ends
    // with newer ones.
    size_t i = 0;
    for (Token &token : core_) {
      while (i < core.tokens.size() && !core.tokens[i].same_as(token))
        ++i;
      if (i == core.tokens.size())
        break;
      const Token &signaled = core.tokens[i];
      const auto *replay_depth =
          reinterpret_cast<const uint8_t *>(signaled.replay_depth);
      token.exit_requested =
          replay_depth ? signaled.depth >= *replay_depth - config_.lookahead
                       : exit_signals[i] != 0;
    }
  }

  uint32_t launch(Stage stage, const std::vector<Token> &tokens,
                  const std::vector<int64_t> &pages) {
    const uint32_t id = last_stage_ + 1;
    // The slot was last used kSlots stages ago.
    wait(id - kSlots);
    const int64_t width = config_.max_batch_size, n = tokens.size();
    const auto graph =
        std::find_if(graphs_.begin(), graphs_.end(),
                     [&](const Graphs &g) { return g.batch_size >= n; });
    if (graph == graphs_.end())
      throw std::runtime_error("The batch exceeds the largest captured graph");
    int32_t *inputs = reinterpret_cast<int32_t *>(config_.inputs_host) +
                      id % kSlots * kInputFields * width;
    for (int64_t i = 0; i < graph->batch_size; ++i) {
      const bool real = i < n;
      const int64_t values[kInputFields] = {
          real ? tokens[i].row : config_.padding_slot + i - n,
          real ? tokens[i].seq_len : 1,
          // At full depth, a padding row has no KV versions to release.
          real ? tokens[i].depth : (stage == kCoda ? config_.loop_steps : 0),
          real ? tokens[i].row : config_.padding_row,
          real && tokens[i].has_successor(),
          real && stage == kCoda ? pages[i] : -1,
          real && stage == kCoda && tokens[i].samples ? int64_t(random_() >> 1)
                                                      : -1,
      };
      for (int64_t f = 0; f < kInputFields; ++f)
        inputs[f * width + i] = int32_t(values[f]);
    }
    const int64_t input_size = kInputFields * width * sizeof(int32_t);
    check(cuMemcpyHtoDAsync_v2(config_.inputs + stage * input_size, inputs,
                               input_size, stream_),
          "cuMemcpyHtoDAsync");
    const bool samples = std::any_of(tokens.begin(), tokens.end(),
                                     [](const Token &t) { return t.samples; });
    const int64_t exec = stage == kCore ? graph->core
                         : samples      ? graph->sampling_coda
                                        : graph->coda;
    check(cuGraphLaunch(reinterpret_cast<void *>(exec), stream_),
          "cuGraphLaunch");
    check(cuMemcpyDtoHAsync_v2(outputs_host(id), config_.outputs,
                               n * sizeof(int32_t), stream_),
          "cuMemcpyDtoHAsync");
    check(cuStreamWriteValue32_v2(stream_, config_.stage_done, id, 0),
          "cuStreamWriteValue32");
    last_stage_ = id;
    return id;
  }

  int32_t *outputs_host(uint32_t id) const {
    return reinterpret_cast<int32_t *>(config_.outputs_host) +
           id % kSlots * config_.max_batch_size;
  }

  // Waits until the stage has completed and returns its outputs.
  const int32_t *wait(uint32_t id) const {
    const auto *done = reinterpret_cast<const uint32_t *>(config_.stage_done);
    for (uint32_t spins = 1;
         int32_t(__atomic_load_n(done, __ATOMIC_ACQUIRE) - id) < 0; ++spins) {
      std::this_thread::yield();
      // A failed launch never writes the flag.
      if (spins % (1 << 20) == 0) {
        const int code = cuStreamQuery(stream_);
        if (code != kNotReady)
          check(code, "A decode step");
      }
    }
    return outputs_host(id);
  }

  const Config config_;
  void *const stream_;
  void *context_ = nullptr;
  std::vector<Graphs> graphs_;

  // Owned by the thread while it runs and does not give Python a turn.
  std::vector<Token> core_, coda_;
  std::optional<Launched> last_core_; // only with lookahead exits
  std::optional<Launched> last_coda_; // before its results are published
  int64_t num_pages_ = 0, used_pages_ = 0;
  std::atomic<uint32_t> last_stage_{0};
  std::mt19937 random_;

  std::atomic<int64_t> pending_{0}; // batches that Python has to process
  std::vector<int64_t> dropped_; // owned by Python until it has processed all
  std::atomic<bool> admit_{false}, pause_{false};
  std::atomic<int64_t> turn_{kNone};

  std::mutex mutex_; // guards the members below
  std::condition_variable changed_;
  std::deque<std::vector<Result>> results_;
  std::exception_ptr error_;
  bool running_ = false, quit_ = false;
  std::thread thread_;
};

LoopScheduler *loop(int64_t handle) {
  return reinterpret_cast<LoopScheduler *>(handle);
}

} // namespace

// Exposes a method of LoopScheduler, with array arguments as addresses.
#define EXPORT(name, call, ...)                                                \
  TVM_FFI_DLL_EXPORT_TYPED_FUNC(                                               \
      name, [](int64_t self, ##__VA_ARGS__) { return loop(self)->call; })

TVM_FFI_DLL_EXPORT_TYPED_FUNC(create, [](int64_t config) {
  return reinterpret_cast<int64_t>(
      new LoopScheduler(*reinterpret_cast<const Config *>(config)));
});
TVM_FFI_DLL_EXPORT_TYPED_FUNC(destroy, [](int64_t self) { delete loop(self); });
EXPORT(start, start(reinterpret_cast<const Token *>(tokens), n), int64_t tokens,
       int64_t n);
EXPORT(add, add(reinterpret_cast<const Token *>(tokens), n), int64_t tokens,
       int64_t n);
EXPORT(poll, poll(reinterpret_cast<Result *>(out)), int64_t out);
EXPORT(tokens, tokens(reinterpret_cast<Token *>(out)), int64_t out);
EXPORT(unpublished, unpublished(reinterpret_cast<Token *>(out)), int64_t out);
EXPORT(drop, drop(uid), int64_t uid);
EXPORT(lend, lend(num_pages), int64_t num_pages);
EXPORT(pause, pause());
EXPORT(running, running());
EXPORT(ack, ack());
EXPORT(request_turn, request_turn());
EXPORT(turn, turn());
EXPORT(end_turn, end_turn());
EXPORT(publish, publish());
EXPORT(return_pages, return_pages());
EXPORT(needed_pages, needed_pages());
