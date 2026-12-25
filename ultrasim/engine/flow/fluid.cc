// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// The flow engine: a flow-level (fluid) network for a lowered SimProgram. The operation graph is
// the kernel's drain (simulation_kernel.cuh run_drain:
// countdowns and maxima); the network is fluid: every flow on the wire takes its max-min fair
// share of each directed link it crosses (weighted progressive filling: weight 1 on its data
// route in wire bytes, its acknowledgement bytes a wire byte on its ACK route), capped at its
// declared rate. A NIC entry (a queued peer connection or a step VOQ, sim_image.cc ring_keys)
// puts one member on the wire at a time, the earliest opened first. A flow is sent when its last
// wire byte leaves the NIC and arrives `prop_ns` later (wire delays plus the last frame's
// serialization at each later hop). No DCQCN, PFC, ECN, window or queueing delay.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <queue>
#include <vector>

namespace {

constexpr int kClose = 0;
constexpr int kOpen = 1;
constexpr int kArrive = 2;
constexpr double kInf = std::numeric_limits<double>::infinity();

struct Event {
  double t;
  int64_t seq;
  int type;
  int64_t id;
};
struct EventLater {
  bool operator()(const Event& a, const Event& b) const {
    return a.t > b.t || (a.t == b.t && a.seq > b.seq);
  }
};
struct Waiting {
  double t;
  int64_t flow;
};
struct WaitingLater {
  bool operator()(const Waiting& a, const Waiting& b) const {
    return a.t > b.t || (a.t == b.t && a.flow > b.flow);
  }
};

struct Solver {
  // operations
  int64_t n_ops;
  const int64_t *kind, *dur, *succ_off, *succ_idx, *waiter_off, *waiter_idx, *rel_off, *rel_idx;
  int64_t wait_kind;
  // flows
  int64_t n_flows;
  const double *wire, *cap, *prop;
  const int64_t *latency, *successor, *completion, *output, *sent_op, *entry;
  const int64_t *lk_off, *lk_idx;
  const double* lk_w;
  // links
  int64_t n_links;
  const double* link_cap;
  // outputs
  double *op_finish, *flow_start, *flow_sent, *flow_arrive;

  std::priority_queue<Event, std::vector<Event>, EventLater> pq;
  int64_t seq = 0;
  std::vector<int64_t> pred_left, joins_left, outs_left;
  std::vector<double> rel_t, join_t, out_t;
  std::vector<std::priority_queue<Waiting, std::vector<Waiting>, WaitingLater>> entry_q;
  std::vector<int64_t> entry_head;
  std::vector<int64_t> active, active_pos;
  std::vector<double> rem, rate;
  bool dirty = false;
  // rate solve scratch
  std::vector<int64_t> link_stamp, touched, unfrozen;
  std::vector<double> resid, weight;
  int64_t stamp = 0;
  int64_t events = 0, solves = 0, iterations = 0, most_active = 0, loops = 0, forced = 0;

  void push(double t, int type, int64_t id) { pq.push({t, seq++, type, id}); }

  void join(int64_t op, double t) {
    join_t[op] = std::max(join_t[op], t);
    if (--joins_left[op] == 0) push(join_t[op], kClose, op);
  }
  void ready(int64_t op, double t) {
    if (kind[op] == wait_kind) {
      join(op, t);
    } else {
      push(t + static_cast<double>(dur[op]), kClose, op);
    }
  }
  void release_pred(int64_t op, double t) {
    rel_t[op] = std::max(rel_t[op], t);
    if (--pred_left[op] == 0) ready(op, rel_t[op]);
  }
  void count_output(int64_t op, double t) {
    out_t[op] = std::max(out_t[op], t);
    if (--outs_left[op] == 0) {
      for (int64_t k = waiter_off[op]; k < waiter_off[op + 1]; ++k) join(waiter_idx[k], out_t[op]);
    }
  }
  void close(int64_t op, double t) {
    op_finish[op] = t;
    for (int64_t k = succ_off[op]; k < succ_off[op + 1]; ++k) release_pred(succ_idx[k], t);
    for (int64_t k = rel_off[op]; k < rel_off[op + 1]; ++k) {
      const int64_t f = rel_idx[k];
      push(t + static_cast<double>(latency[f]), kOpen, f);
    }
  }
  void arrive(int64_t f, double t) {
    flow_arrive[f] = t;
    if (successor[f] >= 0) {
      push(t + static_cast<double>(latency[successor[f]]), kOpen, successor[f]);
    }
    if (completion[f] >= 0) release_pred(completion[f], t);
    if (output[f] >= 0) count_output(output[f], t);
  }
  void start_next(int64_t e) {
    auto& q = entry_q[e];
    if (q.empty()) {
      entry_head[e] = -1;
      return;
    }
    const int64_t f = q.top().flow;
    q.pop();
    entry_head[e] = f;
    rem[f] = wire[f];
    rate[f] = 0;
    active_pos[f] = static_cast<int64_t>(active.size());
    active.push_back(f);
    most_active = std::max<int64_t>(most_active, active.size());
    dirty = true;
  }
  void open(int64_t f, double t) {
    flow_start[f] = t;
    const int64_t e = entry[f];
    if (wire[f] <= 0 || e < 0) {
      flow_sent[f] = t;
      if (sent_op[f] >= 0) count_output(sent_op[f], t);
      arrive(f, t);
      return;
    }
    entry_q[e].push({t, f});
    if (entry_head[e] < 0) start_next(e);
  }
  void sent(int64_t f, double t) {
    const int64_t at = active_pos[f];
    const int64_t last = active.back();
    active[at] = last;
    active_pos[last] = at;
    active.pop_back();
    active_pos[f] = -1;
    flow_sent[f] = t;
    if (sent_op[f] >= 0) count_output(sent_op[f], t);
    push(t + prop[f], kArrive, f);
    start_next(entry[f]);
    dirty = true;
  }

  // Weighted max-min fair rates of the flows on the wire (progressive filling).
  void solve_rates() {
    ++solves;
    ++stamp;
    touched.clear();
    for (int64_t f : active) {
      for (int64_t k = lk_off[f]; k < lk_off[f + 1]; ++k) {
        const int64_t l = lk_idx[k];
        if (link_stamp[l] != stamp) {
          link_stamp[l] = stamp;
          resid[l] = link_cap[l];
          weight[l] = 0;
          touched.push_back(l);
        }
        weight[l] += lk_w[k];
      }
    }
    unfrozen.assign(active.begin(), active.end());
    double level = 0;
    while (!unfrozen.empty()) {
      ++iterations;
      double step = kInf;
      for (int64_t l : touched) {
        if (weight[l] > 1e-12) step = std::min(step, resid[l] / weight[l]);
      }
      for (int64_t f : unfrozen) step = std::min(step, cap[f] - level);
      if (step < 0) step = 0;
      level += step;
      for (int64_t l : touched) {
        if (weight[l] > 1e-12) resid[l] -= step * weight[l];
      }
      size_t kept = 0;
      for (int64_t f : unfrozen) {
        bool frozen = cap[f] - level <= 1e-12 * cap[f];
        for (int64_t k = lk_off[f]; !frozen && k < lk_off[f + 1]; ++k) {
          const int64_t l = lk_idx[k];
          frozen = resid[l] <= 1e-9 * link_cap[l];
        }
        if (frozen) {
          rate[f] = level;
        } else {
          unfrozen[kept++] = f;
        }
      }
      // a pass that freezes no flow (a non-finite cap or a residual that cannot reach zero) would
      // repeat forever: every flow left takes the level, and the solve counts it
      if (kept == unfrozen.size()) {
        for (int64_t f : unfrozen) rate[f] = level;
        ++forced;
        kept = 0;
      }
      // the frozen flows leave the weights after every flow was tested at this level
      for (int64_t l : touched) weight[l] = 0;
      unfrozen.resize(kept);
      for (int64_t f : unfrozen) {
        for (int64_t k = lk_off[f]; k < lk_off[f + 1]; ++k) weight[lk_idx[k]] += lk_w[k];
      }
    }
  }

  int64_t run() {
    rel_t.assign(n_ops, 0);
    join_t.assign(n_ops, 0);
    out_t.assign(n_ops, 0);
    int64_t entries = 0;
    for (int64_t f = 0; f < n_flows; ++f) entries = std::max(entries, entry[f] + 1);
    entry_q.resize(entries);
    entry_head.assign(entries, -1);
    active_pos.assign(n_flows, -1);
    rem.assign(n_flows, 0);
    rate.assign(n_flows, 0);
    link_stamp.assign(n_links, 0);
    resid.assign(n_links, 0);
    weight.assign(n_links, 0);
    for (int64_t op = 0; op < n_ops; ++op) op_finish[op] = -1;
    for (int64_t f = 0; f < n_flows; ++f) flow_start[f] = flow_sent[f] = flow_arrive[f] = -1;
    double now = 0;
    for (int64_t op = 0; op < n_ops; ++op) {
      if (pred_left[op] == 0) ready(op, 0);
    }
    while (true) {
      const double t_event = pq.empty() ? kInf : pq.top().t;
      double t_sent = kInf;
      int64_t next = -1;
      for (int64_t f : active) {
        if (rate[f] > 0 && now + rem[f] / rate[f] < t_sent) {
          t_sent = now + rem[f] / rate[f];
          next = f;
        }
      }
      double t = std::min(t_event, t_sent);
      if (t == kInf) break;
      if (t < now) t = now;
      const double dt = t - now;
      for (int64_t f : active) rem[f] -= rate[f] * dt;
      now = t;
      // the flow that set the instant is sent at it, whatever rounding left of its bytes, so a
      // remainder below the clock's resolution cannot hold time still
      if (next >= 0 && t_sent <= t_event) rem[next] = 0;
      std::vector<int64_t> done;
      for (int64_t f : active) {
        if (rem[f] <= 1e-6 + 1e-9 * wire[f] || rem[f] <= rate[f] * 1e-3) done.push_back(f);
      }
      if (++loops % (int64_t{1} << 22) == 0) {
        std::fprintf(stderr,
                     "FLOW-ENGINE progress now_ns %.0f active %zu events %lld pending %zu\n", now,
                     active.size(), static_cast<long long>(events), pq.size());
      }
      std::sort(done.begin(), done.end());
      for (int64_t f : done) sent(f, now);
      while (!pq.empty() && pq.top().t <= now + 1e-9) {
        const Event ev = pq.top();
        pq.pop();
        ++events;
        const double at = std::max(ev.t, now);
        if (ev.type == kClose) {
          close(ev.id, at);
        } else if (ev.type == kOpen) {
          open(ev.id, at);
        } else {
          arrive(ev.id, at);
        }
      }
      if (dirty) {
        solve_rates();
        dirty = false;
      }
    }
    int64_t unfinished = 0;
    for (int64_t op = 0; op < n_ops; ++op) unfinished += op_finish[op] < 0;
    return unfinished;
  }
};

}  // namespace

extern "C" int64_t ultrasim_flow_solve(
    int64_t n_ops, const int64_t* kind, const int64_t* dur, const int64_t* pred,
    const int64_t* succ_off, const int64_t* succ_idx, const int64_t* waiter_off,
    const int64_t* waiter_idx, const int64_t* wait_join, const int64_t* outputs_left,
    const int64_t* rel_off, const int64_t* rel_idx, int64_t wait_kind, int64_t n_flows,
    const double* wire, const double* cap, const double* prop, const int64_t* latency,
    const int64_t* successor, const int64_t* completion, const int64_t* output,
    const int64_t* sent_op, const int64_t* entry, const int64_t* lk_off, const int64_t* lk_idx,
    const double* lk_w, int64_t n_links, const double* link_cap, double* op_finish,
    double* flow_start, double* flow_sent, double* flow_arrive, int64_t* counters) {
  Solver s;
  s.n_ops = n_ops;
  s.kind = kind;
  s.dur = dur;
  s.succ_off = succ_off;
  s.succ_idx = succ_idx;
  s.waiter_off = waiter_off;
  s.waiter_idx = waiter_idx;
  s.rel_off = rel_off;
  s.rel_idx = rel_idx;
  s.wait_kind = wait_kind;
  s.n_flows = n_flows;
  s.wire = wire;
  s.cap = cap;
  s.prop = prop;
  s.latency = latency;
  s.successor = successor;
  s.completion = completion;
  s.output = output;
  s.sent_op = sent_op;
  s.entry = entry;
  s.lk_off = lk_off;
  s.lk_idx = lk_idx;
  s.lk_w = lk_w;
  s.n_links = n_links;
  s.link_cap = link_cap;
  s.op_finish = op_finish;
  s.flow_start = flow_start;
  s.flow_sent = flow_sent;
  s.flow_arrive = flow_arrive;
  s.pred_left.assign(pred, pred + n_ops);
  s.outs_left.assign(outputs_left, outputs_left + n_ops);
  s.joins_left.assign(wait_join, wait_join + n_ops);
  const int64_t unfinished = s.run();
  counters[0] = s.events;
  counters[1] = s.solves;
  counters[2] = s.iterations;
  counters[3] = s.most_active;
  counters[4] = unfinished;
  counters[5] = s.forced;
  return unfinished;
}
