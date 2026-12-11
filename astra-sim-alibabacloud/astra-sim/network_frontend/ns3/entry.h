/* 
*Copyright (c) 2024, Alibaba Group;
*Licensed under the Apache License, Version 2.0 (the "License");
*you may not use this file except in compliance with the License.
*You may obtain a copy of the License at

*   http://www.apache.org/licenses/LICENSE-2.0

*Unless required by applicable law or agreed to in writing, software
*distributed under the License is distributed on an "AS IS" BASIS,
*WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
*See the License for the specific language governing permissions and
*limitations under the License.
*/

#ifndef __ENTRY_H__
#define __ENTRY_H__

#undef PGO_TRAINING
#define PATH_TO_PGO_CONFIG "path_to_pgo_config"
#define _QPS_PER_CONNECTION_  1
#include "common.h"
#include <deque>
#include <set>
#include <tuple>
#include <algorithm>
#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/error-model.h"
#include "ns3/global-route-manager.h"
#include "ns3/internet-module.h"
#include "ns3/ipv4-static-routing-helper.h"
#include "ns3/packet.h"
#include "ns3/point-to-point-helper.h"
#include "ns3/qbb-helper.h"
#include <fstream>
#include <iostream>
#include <ns3/rdma-client-helper.h>
#include <ns3/rdma-client.h>
#include <ns3/rdma-driver.h>
#include <ns3/rdma.h>
#include <ns3/sim-setting.h>
#include <ns3/switch-node.h>
#include <time.h>
#include <unordered_map>
#include <mutex>
#include <vector>
#ifdef NS3_MTP
#include "ns3/mtp-interface.h"
#endif
#include <map>
#include <set>
#include <tuple>
#include"SimCCL/mock/MockNcclQps.h"
#include "SimCCL/mock/MockNcclLog.h"
using namespace ns3;
using namespace std;


std::map<std::pair<std::pair<int, int>,int>, AstraSim::ncclFlowTag> receiver_pending_queue;


// FIX-025: persistent connections. Flows of one communicator, channel and pair (and NVLS mode) share a connection,
// whose QPs keep the sports allocated when it is first used; the messages posted on a QP are sent in order
// (RdmaHw::PostMessage), as NCCL sends on one connection per channel and peer. conn_unsent / conn_unacked hold,
// per (sport, (src, dst)), the flow tags of the messages posted on that QP that are not yet sent / acknowledged.
typedef std::tuple<int, int, int, int, int> ConnKey;  // (src, dst, comm, channel, nvls)
struct Conn {
  std::vector<uint16_t> ports;  // one per QP
  std::vector<uint64_t> bytes;  // posted on each QP
  uint64_t next = 0;            // FIX-028: the QP of the next message when QP_SPLIT is 0
};
std::map<ConnKey, Conn> conns;
// FIX-028: sports planned before the run: (src, dst, comm, channel, nvls, qp) -> sport; per pair, the planned sports
std::map<std::tuple<int, int, int, int, int, int>, uint16_t> sport_plan;
std::set<std::tuple<uint32_t, uint32_t, uint32_t>> planned_ports;  // (sport, src, dst)
// FIX-030: framework-layer scheduling (FW_SCHED). A gate per GPU: items by (class priority, readiness order).
struct FwItem {
  bool coll;       // collective message (else injected flow id)
  uint32_t id;
  int dst;
  uint64_t left;   // bytes not yet released
  uint16_t sport;
  bool nvls;
  AstraSim::ncclFlowTag tag;
};
struct FwGate {
  std::map<std::pair<uint32_t, uint64_t>, FwItem> q;
  uint64_t inflight = 0, seq = 0;
};
std::vector<FwGate> fw_gates;
std::vector<uint64_t> fw_ready_ns, fw_unacked;  // per injected flow
std::vector<uint8_t> fw_pg;                     // the network pg of the flow's chunks
FILE *sinc_log = nullptr;  // FIX-030 (SINC_LOG_FILE)
void sinc_ready(uint32_t i);
void sinc_done(uint32_t i);
void sinc_load();
void sinc_tick();
std::map<std::pair<int, std::pair<int, int>>, std::deque<AstraSim::ncclFlowTag>> conn_unsent, conn_unacked;
struct task1 {
  int src;
  int dest;
  int type;
  uint64_t count;
  void *fun_arg;
  void (*msg_handler)(void *fun_arg);
  double schTime; 
};
map<std::pair<int, std::pair<int, int>>, struct task1> expeRecvHash;
map<std::pair<int, std::pair<int, int>>, uint64_t> recvHash;
map<std::pair<int, std::pair<int, int>>, struct task1> sentHash;
map<std::pair<int, int>, int64_t> nodeHash;
map<std::pair<int,std::pair<int,int>>,int> waiting_to_sent_callback;  
map<std::pair<int,std::pair<int,int>>,int>waiting_to_notify_receiver;
map<std::pair<int,std::pair<int,int>>,uint64_t>received_chunksize;  
map<std::pair<int,std::pair<int,int>>,uint64_t>sent_chunksize;

// FIX-014: flows from FLOW_FILE run beside the workload and bypass astra-sim; the run ends when
// the workload and every injected flow are done. The key set is fixed before the simulation starts.
std::map<std::tuple<uint32_t, uint32_t, uint32_t>, uint32_t> injected_keys;  // (sport, src, dst) -> flow index
std::atomic<uint32_t> injected_left{0};
// FIX-020: dependencies between injected flows. dag_pending / dag_ready of a flow are only touched on the LP of
// that flow's source (completions arrive there through ScheduleWithContext), so no lock is needed.
std::vector<std::vector<uint32_t>> dag_children;
std::vector<uint32_t> dag_pending;
std::vector<uint64_t> dag_ready_ns;
std::vector<uint16_t> injected_ports;
std::atomic<bool> workload_done{false};
std::atomic<bool> finishing{false};

bool is_injected(Ptr<RdmaQueuePair> q, uint32_t sid, uint32_t did) {
  return injected_keys.count(std::make_tuple((uint32_t)q->sport, sid, did)) > 0;
}

void write_connections();  // FIX-028

void finish_simulation() {
  if (finishing.exchange(true))
    return;
  for (auto it = nodeHash.begin(); it != nodeHash.end(); it++) {
    pair<int, int> p = it->first;
    if (p.second == 0) {
      std::cout << "sim_finish on sent, " << " Thread id: " << pthread_self() << std::endl;
      cout << "All data sent from node " << p.first << " is " << it->second << "\n";
    } else {
      std::cout << "sim_finish on received, " << " Thread id: " << pthread_self() << std::endl;
      cout << "All data received by node " << p.first << " is " << it->second << "\n";
    }
  }
  finish_monitor("finished");
  write_connections();  // FIX-028
  if (sinc_log)  // FIX-030
    fclose(sinc_log);
  exit(0);
}

void dag_noop() {}
void dag_dep_done(uint32_t i, uint64_t done_ns);

bool is_barrier(const InjectedFlow &f) { return injected_dag && f.size == 0 && f.src == f.dst; }

// A barrier completes: its dependents hear about it on their own LPs, as after a flow's completion.
void dag_barrier_fire(uint32_t i) {
  for (uint32_t c : dag_children[i])
    Simulator::ScheduleWithContext(injected_flows[c].src, Time(0), &dag_dep_done, c,
                                   (uint64_t)Simulator::Now().GetNanoSeconds());
}

void fw_ready(uint32_t i);
void dag_start(uint32_t i) {
  if (fw_sched) {  // FIX-030
    fw_ready(i);
    return;
  }
  const InjectedFlow &f = injected_flows[i];
  Ptr<RdmaDriver> rdma = n.Get(f.src)->GetObject<RdmaDriver>();
  rdma->DisableNVLS();  // as RdmaClient::StartApplication does for a flow without NVLS
  rdma->AddQueuePair(f.src, f.dst, 0, f.size, f.pg, serverAddress[f.src], serverAddress[f.dst], injected_ports[i],
                     f.dport, has_win ? (global_t == 1 ? maxBdp : pairBdp[n.Get(f.src)][n.Get(f.dst)]) : 0,
                     global_t == 1 ? maxRtt : pairRtt[f.src][f.dst], MakeCallback(&dag_noop), MakeCallback(&dag_noop));
}

// Runs on the LP of flow i's source: one of its dependencies completed at done_ns.
void dag_dep_done(uint32_t i, uint64_t done_ns) {
  dag_ready_ns[i] = std::max(dag_ready_ns[i], done_ns);
  if (--dag_pending[i] > 0)
    return;
  const InjectedFlow &f = injected_flows[i];
  uint64_t start = std::max((uint64_t)llround(f.start_s * 1e9), dag_ready_ns[i] + f.delay_ns);
  Simulator::Schedule(NanoSeconds(start - Simulator::Now().GetNanoSeconds()), is_barrier(f) ? &dag_barrier_fire : &dag_start, i);
}

void start_injected_flows() {
  dag_children.assign(injected_flows.size(), {});
  dag_pending.assign(injected_flows.size(), 0);
  dag_ready_ns.assign(injected_flows.size(), 0);
  injected_ports.assign(injected_flows.size(), 0);
  uint32_t barriers = 0;
  for (uint32_t i = 0; i < injected_flows.size(); i++) {
    const InjectedFlow &f = injected_flows[i];
    if (is_barrier(f)) {
      if (f.src >= node_num || n.Get(f.src)->GetNodeType() != 0 || f.start_s < 0) {
        std::cerr << "invalid barrier in " << flow_file << ": line " << i << std::endl;
        exit(-1);
      }
      barriers++;
      if (f.deps.empty()) {
        Simulator::ScheduleWithContext(f.src, NanoSeconds(llround(f.start_s * 1e9)), &dag_barrier_fire, i);
        continue;
      }
      dag_pending[i] = f.deps.size();
      for (uint32_t d : f.deps)
        dag_children[d].push_back(i);
      continue;
    }
    if (f.src >= node_num || f.dst >= node_num || n.Get(f.src)->GetNodeType() != 0 ||
        n.Get(f.dst)->GetNodeType() != 0 || f.src == f.dst || f.size == 0 || f.pg > 7 || f.start_s < 0) {
      std::cerr << "invalid flow in " << flow_file << ": " << f.src << " " << f.dst << " " << f.pg << " "
                << f.dport << " " << f.size << " " << f.start_s << std::endl;
      exit(-1);
    }
    uint16_t port = portNumber[f.src][f.dst]++;
    injected_keys[std::make_tuple((uint32_t)port, f.src, f.dst)] = i;
    injected_ports[i] = port;
    if (!f.deps.empty()) {
      dag_pending[i] = f.deps.size();
      for (uint32_t d : f.deps)
        dag_children[d].push_back(i);
      continue;
    }
    if (fw_sched) {  // FIX-030
      Simulator::ScheduleWithContext(f.src, Seconds(f.start_s), &fw_ready, i);
      continue;
    }
    RdmaClientHelper clientHelper(
        f.pg, serverAddress[f.src], serverAddress[f.dst], port, f.dport, f.size,
        has_win ? (global_t == 1 ? maxBdp : pairBdp[n.Get(f.src)][n.Get(f.dst)]) : 0,
        global_t == 1 ? maxRtt : pairRtt[f.src][f.dst], nullptr, nullptr, 0, f.src, f.dst);
    ApplicationContainer appCon = clientHelper.Install(n.Get(f.src));
    appCon.Start(Seconds(f.start_s));
  }
  if (injected_keys.size() != injected_flows.size() - barriers) {
    std::cerr << "FLOW_FILE has more than 65536 flows between one pair" << std::endl;
    exit(-1);
  }
  injected_left = injected_flows.size() - barriers;
  if (fw_sched) {  // FIX-030
    fw_gates.assign(node_num, FwGate());
    fw_ready_ns.assign(injected_flows.size(), 0);
    fw_unacked.assign(injected_flows.size(), 0);
    fw_pg.assign(injected_flows.size(), 3);
  }
  if (fw_sched == 2) {
    if (!priority_sched) {
      std::cerr << "FW_SCHED 2 (Sincronia-style) needs PRIORITY_SCHED 1" << std::endl;
      exit(-1);
    }
    sinc_load();
    if (!sinc_log_file.empty())
      sinc_log = fopen(sinc_log_file.c_str(), "w");
    Simulator::Schedule(NanoSeconds(fw_tick_ns), &sinc_tick);
  }
  if (!injected_flows.empty())
    std::cout << "injected flows: " << injected_flows.size() - barriers << ", barriers: " << barriers << std::endl;
}

bool is_sending_finished(int src,int dst,AstraSim::ncclFlowTag flowTag){
  int tag_id = flowTag.current_flow_id;
  if (waiting_to_sent_callback.count(
          std::make_pair(tag_id, std::make_pair(src, dst)))) {
    if (--waiting_to_sent_callback[std::make_pair(
            tag_id, std::make_pair(src, dst))] == 0) {
      waiting_to_sent_callback.erase(
          std::make_pair(tag_id, std::make_pair(src, dst)));
      return true;
    }
  }
  return false;
}

bool is_receive_finished(int src,int dst,AstraSim::ncclFlowTag flowTag){
  int tag_id = flowTag.current_flow_id;
  map<std::pair<int,std::pair<int,int>>,int>::iterator it;
  MockNcclLog* NcclLog = MockNcclLog::getInstance();
  if (waiting_to_notify_receiver.count(
          std::make_pair(tag_id, std::make_pair(src, dst)))) {
    NcclLog->writeLog(NcclLogLevel::DEBUG," is_receive_finished waiting_to_notify_receiver  tag_id  %d src  %d dst  %d count  %d",tag_id,src,dst,waiting_to_notify_receiver[std::make_pair(
                     tag_id, std::make_pair(src, dst))]);
    if (--waiting_to_notify_receiver[std::make_pair(
            tag_id, std::make_pair(src, dst))] == 0) {
      waiting_to_notify_receiver.erase(
          std::make_pair(tag_id, std::make_pair(src, dst)));
      return true;
    }
  }
  return false;
}

uint16_t alloc_port(int src, int dst) {
  uint32_t port = portNumber[src][dst]++;
  // FIX-020: after the 16-bit counter wraps, skip the ports of injected flows between the same pair; reusing one
  // made the collective flow look injected and the workload never heard that it finished.
  // FIX-028: and the ports of planned connections
  for (uint32_t tries = 0; injected_keys.count(std::make_tuple((uint32_t)(uint16_t)port, (uint32_t)src, (uint32_t)dst)) ||
       planned_ports.count(std::make_tuple((uint32_t)(uint16_t)port, (uint32_t)src, (uint32_t)dst)); tries++) {
    if (tries == 65536) {
      std::cerr << "no free sport between " << src << " and " << dst << ": FLOW_FILE and SPORT_PLAN_FILE use all 65536" << std::endl;
      exit(-1);
    }
    port = portNumber[src][dst]++;
  }
  return (uint16_t)port;
}

// FIX-025: runs on the sender's LP when the flow starts (after send_lat): posts it on its connection's QP.
void conn_post(int src, int dst, uint64_t size, uint16_t sport, bool nvls, AstraSim::ncclFlowTag tag) {
  {
    #ifdef NS3_MTP
    MtpInterface::explicitCriticalSection cs;
    #endif
    auto key = make_pair((int)sport, make_pair(src, dst));
    conn_unsent[key].push_back(tag);
    conn_unacked[key].push_back(tag);
    #ifdef NS3_MTP
    cs.ExitSection();
    #endif
  }
  Ptr<RdmaDriver> rdma = n.Get(src)->GetObject<RdmaDriver>();
  if (nvls)  // as RdmaClient::StartApplication; only read when the post creates a QP
    rdma->EnbaleNVLS();
  else
    rdma->DisableNVLS();
  rdma->m_rdma->PostMessage(src, dst, size, fw_sched == 1 ? 3 : coll_pg, serverAddress[src], serverAddress[dst], sport, 100,  // FIX-029/030
                            has_win ? (global_t == 1 ? maxBdp : pairBdp[n.Get(src)][n.Get(dst)]) : 0,
                            global_t == 1 ? maxRtt : pairRtt[src][dst], MakeNullCallback<void>());
}

// ---- FIX-030: framework-layer scheduling at the sender (RC3 baselines, docs/s4-baselines.md section 9). A gate's
// state belongs to its GPU and is only touched on that GPU's LP (flow starts, SendFlow and completions run there).
void fw_release(int src) {
  FwGate &g = fw_gates[src];
  while (g.inflight < fw_credit && !g.q.empty()) {
    auto it = g.q.begin();
    FwItem &x = it->second;
    if (x.coll) {  // a collective message, whole
      g.inflight += x.left;
      conn_post(src, x.dst, x.left, x.sport, x.nvls, x.tag);
      g.q.erase(it);
      continue;
    }
    const InjectedFlow &f = injected_flows[x.id];
    uint64_t c = std::min(fw_chunk, x.left);
    x.left -= c;
    g.inflight += c;
    Ptr<RdmaDriver> rdma = n.Get(f.src)->GetObject<RdmaDriver>();
    rdma->DisableNVLS();
    rdma->m_rdma->PostMessage(f.src, f.dst, c, fw_pg[x.id], serverAddress[f.src], serverAddress[f.dst],
                              injected_ports[x.id], f.dport,
                              has_win ? (global_t == 1 ? maxBdp : pairBdp[n.Get(f.src)][n.Get(f.dst)]) : 0,
                              global_t == 1 ? maxRtt : pairRtt[f.src][f.dst], MakeNullCallback<void>());
    if (x.left == 0)
      g.q.erase(it);
  }
}

// An injected flow is ready (its start time, or its dependencies done): class priority = its pg in FLOW_FILE.
void fw_ready(uint32_t i) {
  const InjectedFlow &f = injected_flows[i];
  fw_ready_ns[i] = Simulator::Now().GetNanoSeconds();
  fw_unacked[i] = f.size;
  if (fw_sched == 1) {
    FwGate &g = fw_gates[f.src];
    g.q[std::make_pair((uint32_t)f.pg, g.seq++)] = FwItem{false, i, (int)f.dst, f.size, 0, false, AstraSim::ncclFlowTag()};
    fw_release(f.src);
  } else {
    sinc_ready(i);
  }
}

// A collective message after send_lat (instead of conn_post): class priority COLL_PG.
void fw_coll(int src, int dst, uint64_t size, uint16_t sport, bool nvls, AstraSim::ncclFlowTag tag) {
  FwGate &g = fw_gates[src];
  g.q[std::make_pair(coll_pg, g.seq++)] = FwItem{true, 0, dst, size, sport, nvls, tag};
  fw_release(src);
}

// A chunk of injected flow i is acknowledged; true when it was the flow's last (the caller then completes the flow).
// The flow gets one fct.txt line: ready time, whole size.
bool fw_flow_acked(uint32_t i, uint64_t bytes, FILE *fout, Ptr<RdmaQueuePair> q) {
  const InjectedFlow &f = injected_flows[i];
  if (fw_sched == 1) {  // released in a new event (see qp_finish)
    fw_gates[f.src].inflight -= bytes;
    Simulator::Schedule(Time(0), &fw_release, (int)f.src);
  }
  fw_unacked[i] -= bytes;
  if (fw_unacked[i] > 0)
    return false;
  if (fw_sched == 2)
    sinc_done(i);
  uint64_t base_rtt = pairRtt[f.src][f.dst], b = pairBw[f.src][f.dst];
  uint32_t total_bytes = f.size + ((f.size - 1) / packet_payload_size + 1) *
                         (CustomHeader::GetStaticWholeHeaderSize() - IntHeader::GetStaticSize());
  uint64_t now = Simulator::Now().GetNanoSeconds();
  fprintf(fout, "%08x %08x %u %u %lu %lu %lu %lu\n", q->sip.Get(), q->dip.Get(), q->sport, q->dport,
          (unsigned long)f.size, (unsigned long)fw_ready_ns[i], (unsigned long)(now - fw_ready_ns[i]),
          (unsigned long)(base_rtt + total_bytes * 8000000000lu / b));
  fflush(fout);
  return true;
}

// ---- FIX-030: Sincronia-style coflow ordering (FW_SCHED 2). A central coordinator (an event on the public LP every
// FW_TICK_NS, so the decisions do not depend on the thread count) orders the active coflows with Sincronia's BSSI
// (Bottleneck-Select-Scale-Iterate, unit weights) over the bytes their unfinished flows still have to send from each
// GPU and to deliver to each GPU, and starts the flows that became ready since the last tick with the pg of their
// coflow's rank: 1, 2, ... 6 for ranks 0-4 and 5 on (collectives keep COLL_PG). A flow keeps its pg once started.
struct SincCoflow {
  std::map<uint32_t, uint64_t> left;  // port (2 x GPU for its NIC uplink, 2 x GPU + 1 for its downlink) -> bytes
  uint32_t flows = 0;                 // flows not yet finished
  bool active = false;
};
std::vector<int64_t> sinc_of;          // coflow of each injected flow
std::map<int64_t, SincCoflow> sinc_cf;
std::vector<uint32_t> sinc_pending;    // ready flows waiting for the next tick
bool sinc_dirty = false;               // a coflow finished since the last tick
std::map<int64_t, uint32_t> sinc_rank;

void sinc_load() {
  sinc_of.assign(injected_flows.size(), -1);
  std::ifstream f(coflow_file);
  if (!f) {
    std::cerr << "cannot open COFLOW_FILE " << coflow_file << std::endl;
    exit(-1);
  }
  uint64_t i;
  int64_t c;
  while (f >> i >> c)
    if (i < injected_flows.size())
      sinc_of[i] = c;
  for (uint32_t k = 0; k < injected_flows.size(); k++) {
    const InjectedFlow &x = injected_flows[k];
    if (is_barrier(x))
      continue;
    if (sinc_of[k] < 0)
      sinc_of[k] = -1 - (int64_t)k;  // a flow without a coflow is its own
    SincCoflow &cf = sinc_cf[sinc_of[k]];
    cf.left[2 * x.src] += x.size;
    cf.left[2 * x.dst + 1] += x.size;
    cf.flows++;
  }
}

void sinc_order() {
  std::vector<int64_t> c;
  std::map<int64_t, double> w;
  for (auto &it : sinc_cf)
    if (it.second.active) {
      c.push_back(it.first);
      w[it.first] = 1.0;
    }
  std::vector<int64_t> order(c.size());
  for (size_t k = c.size(); k > 0; k--) {
    std::map<uint32_t, uint64_t> load;
    for (int64_t x : c)
      for (auto &p : sinc_cf[x].left)
        load[p.first] += p.second;
    uint32_t b = 0;
    uint64_t most = 0;
    for (auto &p : load)
      if (p.second > most) {
        most = p.second;
        b = p.first;
      }
    int64_t last = c[0];
    double best = -1;
    for (int64_t x : c) {
      auto it = sinc_cf[x].left.find(b);
      if (most == 0 || it == sinc_cf[x].left.end() || it->second == 0)
        continue;
      double r = w[x] / it->second;
      if (best < 0 || r < best) {
        best = r;
        last = x;
      }
    }
    double dl = most ? (double)sinc_cf[last].left[b] : 1.0;
    for (int64_t x : c)
      if (x != last && most) {
        auto it = sinc_cf[x].left.find(b);
        if (it != sinc_cf[x].left.end())
          w[x] -= w[last] * it->second / dl;
      }
    order[k - 1] = last;
    c.erase(std::find(c.begin(), c.end(), last));
  }
  sinc_rank.clear();
  for (size_t k = 0; k < order.size(); k++)
    sinc_rank[order[k]] = k;
}

void sinc_post(uint32_t i) {  // on the flow's source LP
  const InjectedFlow &f = injected_flows[i];
  Ptr<RdmaDriver> rdma = n.Get(f.src)->GetObject<RdmaDriver>();
  rdma->DisableNVLS();
  rdma->m_rdma->PostMessage(f.src, f.dst, f.size, fw_pg[i], serverAddress[f.src], serverAddress[f.dst], injected_ports[i],
                            f.dport, has_win ? (global_t == 1 ? maxBdp : pairBdp[n.Get(f.src)][n.Get(f.dst)]) : 0,
                            global_t == 1 ? maxRtt : pairRtt[f.src][f.dst], MakeNullCallback<void>());
}

void sinc_tick() {  // on the public LP
  {
    #ifdef NS3_MTP
    MtpInterface::explicitCriticalSection cs;
    #endif
    std::vector<uint32_t> ready;
    ready.swap(sinc_pending);
    std::sort(ready.begin(), ready.end());
    for (uint32_t i : ready)
      sinc_cf[sinc_of[i]].active = true;
    if (!ready.empty() || sinc_dirty)
      sinc_order();
    sinc_dirty = false;
    for (uint32_t i : ready) {
      uint32_t r = sinc_rank[sinc_of[i]];
      fw_pg[i] = 1 + std::min<uint32_t>(r, 5);
      if (sinc_log)
        fprintf(sinc_log, "%lu %u %ld %u %u\n", (unsigned long)Simulator::Now().GetNanoSeconds(), i, (long)sinc_of[i], r,
                (unsigned)fw_pg[i]);
      Simulator::ScheduleWithContext(injected_flows[i].src, Time(0), &sinc_post, i);
    }
    #ifdef NS3_MTP
    cs.ExitSection();
    #endif
  }
  if (injected_left > 0)
    Simulator::Schedule(NanoSeconds(fw_tick_ns), &sinc_tick);
}

void sinc_ready(uint32_t i) {
  #ifdef NS3_MTP
  MtpInterface::explicitCriticalSection cs;
  #endif
  sinc_pending.push_back(i);
  #ifdef NS3_MTP
  cs.ExitSection();
  #endif
}

void sinc_done(uint32_t i) {
  #ifdef NS3_MTP
  MtpInterface::explicitCriticalSection cs;
  #endif
  const InjectedFlow &f = injected_flows[i];
  SincCoflow &cf = sinc_cf[sinc_of[i]];
  cf.left[2 * f.src] -= f.size;
  cf.left[2 * f.dst + 1] -= f.size;
  if (--cf.flows == 0) {
    sinc_cf.erase(sinc_of[i]);
    sinc_dirty = true;
  }
  #ifdef NS3_MTP
  cs.ExitSection();
  #endif
}

void SendFlow(int src, int dst, uint64_t maxPacketCount,
              void (*msg_handler)(void *fun_arg), void *fun_arg, int tag, AstraSim::sim_request *request) {
  MockNcclLog*NcclLog = MockNcclLog::getInstance();
  // FIX-025: the connection's QPs (allocated on first use, then fixed); FIX-028: QPS_PER_CONNECTION of them, the
  // message split over them (QP_SPLIT 1, each part at least 1 byte as before) or on the next one in turn (QP_SPLIT 0)
  std::vector<std::pair<uint16_t, uint64_t>> parts;
  {
    #ifdef NS3_MTP
    MtpInterface::explicitCriticalSection cs;
    #endif
    ConnKey key = std::make_tuple(src, dst, request->flowTag.comm, request->flowTag.channel_id, (int)request->flowTag.nvls_on);
    Conn &c = conns[key];
    while (c.ports.size() < qps_per_conn) {
      auto it = sport_plan.find(std::tuple_cat(key, std::make_tuple((int)c.ports.size())));
      c.ports.push_back(it != sport_plan.end() ? it->second : alloc_port(src, dst));
      c.bytes.push_back(0);
    }
    if (qp_split) {
      uint64_t per = (maxPacketCount + qps_per_conn - 1) / qps_per_conn, left = maxPacketCount;
      for (uint32_t k = 0; k < qps_per_conn; k++) {
        uint64_t b = std::min(per, left);
        left -= b;
        parts.push_back({c.ports[k], b ? b : 1});
        c.bytes[k] += parts.back().second;
      }
    } else {
      uint32_t k = c.next++ % qps_per_conn;
      parts.push_back({c.ports[k], maxPacketCount ? maxPacketCount : 1});
      c.bytes[k] += parts.back().second;
    }
    #ifdef NS3_MTP
    cs.ExitSection();
    #endif
  }
  for (auto &part : parts) {
  uint64_t real_PacketCount = part.second;
  uint16_t port = part.first;
  int flow_id = request->flowTag.current_flow_id;
  bool nvls_on = request->flowTag.nvls_on;
  int pg = 3, dport = 100;

  // send_lat bucketing: select latency based on (algorithm, protocol) from NCCL v2.30 tuning.
  // Formula: send_lat_ns = (baseLatencies[algo][proto] + hwLatencies[hw][algo][proto]) * 1000
  // Source: nccl-2.30/src/graph/tuning.cc L150-174
  // Table value 0 = unsupported (algo, proto) combo → use default fallback.
  // NVLINK table: for same-node (intra-node) communication
  static const int send_lat_table_nvlink[7][3] = {
    /* Tree:       baseLat(6.8,14,8.4)+hwLat(0.6,1.25,4) */  {7400, 15250, 12400},
    /* Ring:       baseLat(6.6,14,8.4)+hwLat(0.6,1.9,3.4) */  {7200, 15900, 11800},
    /* CollNetDir: baseLat(0)+hwLat(0,0,3.7)              */  {0, 0, 3700},
    /* CollNetChn: baseLat(0)+hwLat(0,0,2.8)              */  {0, 0, 2800},
    /* NVLS:       baseLat(0)+hwLat(0,0,25)               */  {0, 0, 25000},
    /* NVLS_TREE:  baseLat(0)+hwLat(0,0,25)               */  {0, 0, 25000},
    /* PAT:        baseLat(8)+hwLat(0,0,4), Simple-only   */  {0, 0, 12000},
  };
  // NET table: for cross-node (inter-node) communication
  static const int send_lat_table_net[7][3] = {
    /* Tree:       baseLat(6.8,14,8.4)+hwLat_NET(5,8.5,14)   */  {11800, 22500, 22400},
    /* Ring:       baseLat(6.6,14,8.4)+hwLat_NET(2.7,4,14)    */  {9300, 18000, 22400},
    /* CollNetDir: baseLat(0)+hwLat_NET(0,0,31)               */  {0, 0, 31000},
    /* CollNetChn: baseLat(0)+hwLat_NET(0,0,30)               */  {0, 0, 30000},
    /* NVLS:       baseLat(0)+hwLat_NET(0,0,18)               */  {0, 0, 18000},
    /* NVLS_TREE:  baseLat(0)+hwLat_NET(0,0,20.9)             */  {0, 0, 20900},
    /* PAT:        baseLat(8)+hwLat_NET(0,0,14), Simple-only  */  {0, 0, 22000},
  };

  int send_lat = 6000; // default fallback (6 μs)
  int algo = request->flowTag.algorithm;
  int proto = request->flowTag.protocol;
  if (algo >= 0 && algo < 7 && proto >= 0 && proto < 3) {
    // Dynamic link type detection: use gpus_per_node from flowTag (set by NcclFlowModel)
    int gpus_per_node = request->flowTag.gpus_per_node;
    if (gpus_per_node <= 0) gpus_per_node = 8; // fallback for v2.20 / backward compat
    bool same_node = (src / gpus_per_node) == (dst / gpus_per_node);
    const int (*table)[3] = same_node ? send_lat_table_nvlink : send_lat_table_net;
    int table_val = table[algo][proto];
    if (table_val > 0) { // 0 = unsupported combo, keep default
      send_lat = table_val;
    }
  }
  // AS_SEND_LAT env var overrides everything (highest priority, for A/B experiments).
  // Unit: ns, same as the tables above. Parsed once; -1 means "not set, use table".
  static const int send_lat_override = [NcclLog] {
    const char* send_lat_env = std::getenv("AS_SEND_LAT");
    if (!send_lat_env) {
      std::cout << "send_lat: per-(algorithm, protocol, link) table, unit ns" << std::endl;
      return -1;
    }
    int v = -1;
    try {
      v = std::stoi(send_lat_env);
    } catch (const std::exception& e) {
      v = -1;
    }
    if (v < 0) {
      NcclLog->writeLog(NcclLogLevel::ERROR,"send_lat set error");
      std::cerr << "AS_SEND_LAT must be a non-negative integer in ns, got: " << send_lat_env << std::endl;
      exit(-1);
    }
    std::cout << "send_lat: AS_SEND_LAT override = " << v << " ns" << std::endl;
    return v;
  }();
  if (send_lat_override >= 0) {
    send_lat = send_lat_override;
  }
  flow_input.idx++;
  if(real_PacketCount == 0) real_PacketCount = 1;
    MockNcclLog* NcclLog = MockNcclLog::getInstance();
    NcclLog->writeLog(NcclLogLevel::DEBUG," [Packet sending event]  %dSendFlow to  %d channelid:  %d flow_id  %d srcip  %d dstip  %d size:  %llu at the tick:  %d",src,dst,tag,flow_id,serverAddress[src],serverAddress[dst],maxPacketCount,AstraSim::Sys::boostedTick());
    NcclLog->writeLog(NcclLogLevel::DEBUG," request->flowTag [Packet sending event]  %dSendFlow to  %d tag_id:  %d flow_id  %d srcip  %d dstip  %d size:  %llu at the tick:  %d",request->flowTag.sender_node,request->flowTag.receiver_node,request->flowTag.tag_id,request->flowTag.current_flow_id,serverAddress[src],serverAddress[dst],maxPacketCount,AstraSim::Sys::boostedTick());
  {
    #ifdef NS3_MTP
    MtpInterface::explicitCriticalSection cs;
    #endif
    // FIX-025: posted on the connection's QP instead of a new RdmaClient (a new QP and sport per flow)
    Simulator::ScheduleWithContext(src, NanoSeconds(send_lat), fw_sched == 1 ? &fw_coll : &conn_post, src, dst,
                                   real_PacketCount, port, nvls_on, request->flowTag);  // FIX-030
    waiting_to_sent_callback[std::make_pair(request->flowTag.current_flow_id,std::make_pair(src,dst))]++;
    int waiting = ++waiting_to_notify_receiver[std::make_pair(request->flowTag.current_flow_id,std::make_pair(src,dst))];
    #ifdef NS3_MTP
    cs.ExitSection();
    #endif
    // FIX-027: this log read waiting_to_notify_receiver[(tag_id, src, dst)] outside the critical section; operator[]
    // inserted into the shared map while other LPs' threads changed it (a data race on a std::map)
    NcclLog->writeLog(NcclLogLevel::DEBUG,"waiting_to_notify_receiver  current_flow_id  %d src  %d dst  %d count  %d",request->flowTag.current_flow_id,src,dst,waiting);
  }
  }
}

void notify_receiver_receive_data(int sender_node, int receiver_node,
                                  uint64_t message_size, AstraSim::ncclFlowTag flowTag) {
  {
    #ifdef NS3_MTP
    MtpInterface::explicitCriticalSection cs;   
    #endif                         
    MockNcclLog* NcclLog = MockNcclLog::getInstance();
    NcclLog->writeLog(NcclLogLevel::DEBUG," %d notify recevier:  %d message size:  %llu",sender_node,receiver_node,message_size);
    int tag = flowTag.tag_id;   
    if (expeRecvHash.find(make_pair(
            tag, make_pair(sender_node, receiver_node))) != expeRecvHash.end()) {
      task1 t2 =
          expeRecvHash[make_pair(tag, make_pair(sender_node, receiver_node))];
    MockNcclLog* NcclLog = MockNcclLog::getInstance();
    NcclLog->writeLog(NcclLogLevel::DEBUG," %d notify recevier:  %d message size:  %llu t2.count:  %llu channle id:  %d",sender_node,receiver_node,message_size,t2.count,flowTag.channel_id);
      AstraSim::RecvPacketEventHadndlerData* ehd = (AstraSim::RecvPacketEventHadndlerData*) t2.fun_arg;
      if (message_size == t2.count) {
        NcclLog->writeLog(NcclLogLevel::DEBUG," message_size = t2.count expeRecvHash.erase  %d notify recevier:  %d message size:  %llu channel_id  %d",sender_node,receiver_node,message_size,tag);
        expeRecvHash.erase(make_pair(tag, make_pair(sender_node, receiver_node)));
        #ifdef NS3_MTP
        cs.ExitSection();
        #endif
        assert(ehd->flowTag.current_flow_id == -1 && ehd->flowTag.child_flow_id == -1);
        ehd->flowTag = flowTag;
        t2.msg_handler(t2.fun_arg);
        goto receiver_end_1st_section;
      } else if (message_size > t2.count) {
        recvHash[make_pair(tag, make_pair(sender_node, receiver_node))] =
            message_size - t2.count;
        NcclLog->writeLog(NcclLogLevel::DEBUG,"message_size > t2.count expeRecvHash.erase %d notify recevier:  %d message size:  %llu channel_id  %d",sender_node,receiver_node,message_size,tag);
        expeRecvHash.erase(make_pair(tag, make_pair(sender_node, receiver_node)));
        #ifdef NS3_MTP
        cs.ExitSection();
        #endif
        assert(ehd->flowTag.current_flow_id == -1 && ehd->flowTag.child_flow_id == -1);
        ehd->flowTag = flowTag;
        t2.msg_handler(t2.fun_arg);
        goto receiver_end_1st_section;
      } else {
        t2.count -= message_size;
        expeRecvHash[make_pair(tag, make_pair(sender_node, receiver_node))] = t2;
      }
    } else {
      receiver_pending_queue[std::make_pair(std::make_pair(receiver_node, sender_node),tag)] = flowTag;
      if (recvHash.find(make_pair(tag, make_pair(sender_node, receiver_node))) ==
          recvHash.end()) {
        recvHash[make_pair(tag, make_pair(sender_node, receiver_node))] =
            message_size;
      } else {
        recvHash[make_pair(tag, make_pair(sender_node, receiver_node))] +=
            message_size;
      }
    }
    #ifdef NS3_MTP
    cs.ExitSection();
    #endif
  receiver_end_1st_section:
    {
    #ifdef NS3_MTP
    MtpInterface::explicitCriticalSection cs2;
    #endif  
    if (nodeHash.find(make_pair(receiver_node, 1)) == nodeHash.end()) {
      nodeHash[make_pair(receiver_node, 1)] = message_size;
    } else {
      nodeHash[make_pair(receiver_node, 1)] += message_size;
    }
    #ifdef NS3_MTP
    cs2.ExitSection();
    #endif
    }
  }
}

void notify_sender_sending_finished(int sender_node, int receiver_node,
                                    uint64_t message_size, AstraSim::ncclFlowTag flowTag) {
  { 
    MockNcclLog * NcclLog = MockNcclLog::getInstance();
    #ifdef NS3_MTP
    MtpInterface::explicitCriticalSection cs;
    #endif    
    int tag = flowTag.tag_id;        
    if (sentHash.find(make_pair(tag, make_pair(sender_node, receiver_node))) !=
      sentHash.end()) {
      task1 t2 = sentHash[make_pair(tag, make_pair(sender_node, receiver_node))];
      AstraSim::SendPacketEventHandlerData* ehd = (AstraSim::SendPacketEventHandlerData*) t2.fun_arg;
      ehd->flowTag=flowTag;   
      if (t2.count == message_size) {
        sentHash.erase(make_pair(tag, make_pair(sender_node, receiver_node)));
        if (nodeHash.find(make_pair(sender_node, 0)) == nodeHash.end()) {
          nodeHash[make_pair(sender_node, 0)] = message_size;
        } else {
          nodeHash[make_pair(sender_node, 0)] += message_size;
        }
        #ifdef NS3_MTP
        cs.ExitSection();
        #endif
        t2.msg_handler(t2.fun_arg);
        goto sender_end_1st_section;
      }else{
        NcclLog->writeLog(NcclLogLevel::ERROR,"sentHash msg size != sender_node %d receiver_node %d message_size %lu flow_id ",sender_node,receiver_node,message_size);
      }
    }else{
      NcclLog->writeLog(NcclLogLevel::ERROR,"sentHash cann't find sender_node %d receiver_node %d message_size %lu",sender_node,receiver_node,message_size);
    }       
    #ifdef NS3_MTP
    cs.ExitSection();
    #endif
  }
sender_end_1st_section:
  return;
}


void notify_sender_packet_arrivered_receiver(int sender_node, int receiver_node,
                                    uint64_t message_size, AstraSim::ncclFlowTag flowTag) {
  int tag = flowTag.channel_id;
  if (sentHash.find(make_pair(tag, make_pair(sender_node, receiver_node))) !=
      sentHash.end()) {
    task1 t2 = sentHash[make_pair(tag, make_pair(sender_node, receiver_node))];
    AstraSim::SendPacketEventHandlerData* ehd = (AstraSim::SendPacketEventHandlerData*) t2.fun_arg;
    ehd->flowTag=flowTag;
    if (t2.count == message_size) {
      sentHash.erase(make_pair(tag, make_pair(sender_node, receiver_node)));
      if (nodeHash.find(make_pair(sender_node, 0)) == nodeHash.end()) {
        nodeHash[make_pair(sender_node, 0)] = message_size;
      } else {
        nodeHash[make_pair(sender_node, 0)] += message_size;
      }
      t2.msg_handler(t2.fun_arg);
    }
  }
}

// FIX-009: QpComplete fires on the sender's LP when the last ACK arrives. The receiver's NIC and
// astra-sim state belong to the receiver's LP, so that part runs there, at the same time stamp.
// notify_size 0 means the chunk still has QPs in flight.
// FIX-025: qp_done is false for a message after which the QP (a persistent connection) still has data: its
// receive state must stay.
struct RxFinish {  // the arguments of receiver_qp_finish (an ns-3 event takes at most six)
  uint32_t sid, did;
  uint16_t pg, sport;
  uint64_t notify_size;
  bool qp_done;
};
void receiver_qp_finish(RxFinish a, AstraSim::ncclFlowTag flowTag) {
  uint32_t sid = a.sid, did = a.did;
  uint64_t notify_size = a.notify_size;
  Ptr<RdmaDriver> rdma = n.Get(did)->GetObject<RdmaDriver>();
  if (a.qp_done)
    rdma->m_rdma->DeleteRxQp(serverAddress[sid].Get(), a.pg, a.sport);
  if (notify_size > 0) {
    notify_receiver_receive_data(sid, did, notify_size, flowTag);
  }
}

void qp_finish(FILE *fout, Ptr<RdmaQueuePair> q) {
  uint32_t sid = ip_to_node_id(q->sip), did = ip_to_node_id(q->dip);
  uint64_t base_rtt = pairRtt[sid][did], b = pairBw[sid][did];
  // FIX-025: the message this completion is about (the whole QP for an injected flow)
  uint64_t msg_size = q->m_cbMsgSize;
  uint32_t total_bytes =
      msg_size +
      ((msg_size - 1) / packet_payload_size + 1) *
          (CustomHeader::GetStaticWholeHeaderSize() -
           IntHeader::GetStaticSize()); 
  uint64_t standalone_fct = base_rtt + total_bytes * 8000000000lu / b;
  bool injected = is_injected(q, sid, did);
  if (!(injected && fw_sched)) {
    fprintf(fout, "%08x %08x %u %u %lu %lu %lu %lu\n", q->sip.Get(), q->dip.Get(),
            q->sport, q->dport, msg_size, q->m_cbMsgStart.GetTimeStep(),
            (Simulator::Now() - q->m_cbMsgStart).GetTimeStep(), standalone_fct);
    fflush(fout);
  }

  if (injected) {
    Simulator::ScheduleWithContext(did, Time(0), &receiver_qp_finish,
                                   RxFinish{sid, did, q->m_pg, q->sport, 0, fw_sched ? q->m_cbQpDone : true},
                                   AstraSim::ncclFlowTag());
    uint32_t i = injected_keys.at(std::make_tuple((uint32_t)q->sport, sid, did));
    if (fw_sched && !fw_flow_acked(i, msg_size, fout, q))  // FIX-030: a chunk; the flow goes on
      return;
    for (uint32_t c : dag_children[i])
      Simulator::ScheduleWithContext(injected_flows[c].src, Time(0), &dag_dep_done, c,
                                     (uint64_t)Simulator::Now().GetNanoSeconds());
    if (--injected_left == 0 && workload_done)
      finish_simulation();
    return;
  }

  AstraSim::ncclFlowTag flowTag;
  uint64_t notify_size = 0;
  {
    #ifdef NS3_MTP
    MtpInterface::explicitCriticalSection cs;
    #endif
    MockNcclLog* NcclLog = MockNcclLog::getInstance();
    NcclLog->writeLog(NcclLogLevel::DEBUG,"qp finish, src:  %d did:  %d port:  %d total bytes:  %llu at the tick:  %d",sid,did,q->sport,q->m_size,AstraSim::Sys::boostedTick());
    auto it = conn_unacked.find(make_pair((int)q->sport, make_pair((int)sid, (int)did)));
    if (it == conn_unacked.end() || it->second.empty()) {
      NcclLog->writeLog(NcclLogLevel::ERROR,"could not find the tag, there must be something wrong");
      std::cerr << "qp_finish: no message posted on sport " << q->sport << " from " << sid << " to " << did << std::endl;
      exit(-1);
    }
    flowTag = it->second.front();
    it->second.pop_front();
    if (it->second.empty())
      conn_unacked.erase(it);
    received_chunksize[std::make_pair(flowTag.current_flow_id,std::make_pair(sid,did))]+=msg_size;
    if(is_receive_finished(sid,did,flowTag)) {
      notify_size = received_chunksize[std::make_pair(flowTag.current_flow_id,std::make_pair(sid,did))];
      received_chunksize.erase(std::make_pair(flowTag.current_flow_id,std::make_pair(sid,did)));
    }
    #ifdef NS3_MTP
    cs.ExitSection();
    #endif
  }
  Simulator::ScheduleWithContext(did, Time(0), &receiver_qp_finish,
                                 RxFinish{sid, did, q->m_pg, q->sport, notify_size, q->m_cbQpDone}, flowTag);
  if (fw_sched == 1) {  // FIX-030; released in a new event: this one runs inside QpComplete, before the QP is deleted
    fw_gates[sid].inflight -= msg_size;
    Simulator::Schedule(Time(0), &fw_release, (int)sid);
  }
}

void send_finish(FILE *fout, Ptr<RdmaQueuePair> q) {
  uint32_t sid = ip_to_node_id(q->sip), did = ip_to_node_id(q->dip);
  if (is_injected(q, sid, did))
    return;
  AstraSim::ncclFlowTag flowTag;
  MockNcclLog* NcclLog = MockNcclLog::getInstance();
  NcclLog->writeLog(NcclLogLevel::DEBUG,"[Packet sent from NIC] send finish, src:  %d did:  %d port:  %d srcip  %d dstip  %d total bytes:  %llu at the tick:  %d",sid,did,q->sport,q->sip,q->dip,q->m_size,AstraSim::Sys::boostedTick());
  uint64_t all_sent_chunksize;
  {
    #ifdef NS3_MTP
    MtpInterface::explicitCriticalSection cs;
    #endif
    // FIX-025: called once per message, when its last packet is sent
    auto it = conn_unsent.find(make_pair((int)q->sport, make_pair((int)sid, (int)did)));
    if (it == conn_unsent.end() || it->second.empty()) {
      std::cerr << "send_finish: no message posted on sport " << q->sport << " from " << sid << " to " << did << std::endl;
      exit(-1);
    }
    flowTag = it->second.front();
    it->second.pop_front();
    if (it->second.empty())
      conn_unsent.erase(it);
    sent_chunksize[std::make_pair(flowTag.current_flow_id,std::make_pair(sid,did))]+=q->m_cbMsgSize;
    if(!is_sending_finished(sid,did,flowTag)) {
      #ifdef NS3_MTP
      cs.ExitSection();
      #endif
      return;
    }
    all_sent_chunksize = sent_chunksize[std::make_pair(flowTag.current_flow_id,std::make_pair(sid,did))];
    sent_chunksize.erase(std::make_pair(flowTag.current_flow_id,std::make_pair(sid,did)));
    #ifdef NS3_MTP
    cs.ExitSection();
    #endif
  }
  notify_sender_sending_finished(sid, did, all_sent_chunksize, flowTag);
}

// FIX-028: the links (node, device) a data packet from GPU src to GPU dst with this sport crosses, following the NIC
// choice and each switch's ECMP as the simulator makes them; false when the path leaves the switch fabric.
bool conn_path(int src, int dst, uint16_t sport, std::vector<std::pair<uint32_t, uint32_t>> &links) {
  Ptr<Node> node = n.Get(src);
  uint32_t idx = node->GetObject<RdmaDriver>()->m_rdma->NicIdxFor(src, dst, coll_pg, serverAddress[src], serverAddress[dst], sport, 100);
  for (int hop = 0; hop < 16; hop++) {
    links.push_back({node->GetId(), idx});
    Ptr<NetDevice> dev = node->GetDevice(idx);
    Ptr<Channel> ch = dev->GetChannel();
    Ptr<NetDevice> other = ch->GetDevice(0) == dev ? ch->GetDevice(1) : ch->GetDevice(0);
    node = other->GetNode();
    if (node->GetId() == (uint32_t)dst)
      return true;
    if (node->GetNodeType() != 1)
      return false;
    int e = DynamicCast<SwitchNode>(node)->EcmpEgress(serverAddress[src].Get(), serverAddress[dst].Get(), sport, 100);
    if (e < 0)
      return false;
    idx = e;
  }
  return false;
}

// FIX-028: ideal sport assignment (a reference bound for RC2, docs/s4-baselines.md). Reads the connections of an earlier
// run of the same workload (its CONN_OUTPUT_FILE) and, before the run starts, gives every QP between two servers the
// sport whose path has the least loaded link after adding the QP's bytes (largest QPs first; ties: least total load
// on the path, then the smallest sport). Candidates: the first 256 sports from 32768 free between the pair.
void plan_sports() {
  if (sport_plan_file.empty())
    return;
  std::ifstream f(sport_plan_file);
  if (!f) {
    std::cerr << "cannot open SPORT_PLAN_FILE " << sport_plan_file << std::endl;
    exit(-1);
  }
  struct Row { int src, dst, comm, ch, nvls, k; uint64_t bytes; };
  std::vector<Row> rows;
  Row r;
  uint32_t sport;
  while (f >> r.src >> r.dst >> r.comm >> r.ch >> r.nvls >> r.k >> sport >> r.bytes)
    rows.push_back(r);
  std::stable_sort(rows.begin(), rows.end(), [](const Row &a, const Row &b) { return a.bytes > b.bytes; });
  std::map<std::pair<uint32_t, uint32_t>, uint64_t> load;
  uint32_t planned = 0;
  for (const Row &x : rows) {
    if (x.src < 0 || x.dst < 0 || (uint32_t)x.src >= node_num || (uint32_t)x.dst >= node_num ||
        n.Get(x.src)->GetNodeType() != 0 || n.Get(x.dst)->GetNodeType() != 0) {
      std::cerr << "invalid connection in " << sport_plan_file << ": " << x.src << " " << x.dst << std::endl;
      exit(-1);
    }
    if (x.src / gpus_per_server == x.dst / gpus_per_server)
      continue;  // NVLink
    int best = -1;
    uint64_t best_max = 0, best_sum = 0;
    std::vector<std::pair<uint32_t, uint32_t>> best_links;
    uint32_t tried = 0;
    for (uint32_t p = 32768; p < 65536 && tried < 256; p++) {
      auto pk = std::make_tuple(p, (uint32_t)x.src, (uint32_t)x.dst);
      if (injected_keys.count(pk) || planned_ports.count(pk))
        continue;
      tried++;
      std::vector<std::pair<uint32_t, uint32_t>> links;
      if (!conn_path(x.src, x.dst, p, links))
        continue;
      uint64_t mx = 0, sum = 0;
      for (auto &l : links) {
        uint64_t v = load[l] + x.bytes;
        mx = std::max(mx, v);
        sum += v;
      }
      if (best < 0 || mx < best_max || (mx == best_max && sum < best_sum)) {
        best = p;
        best_max = mx;
        best_sum = sum;
        best_links = links;
      }
    }
    if (best < 0) {
      std::cerr << "no path for the connection " << x.src << " -> " << x.dst << " in " << sport_plan_file << std::endl;
      exit(-1);
    }
    for (auto &l : best_links)
      load[l] += x.bytes;
    sport_plan[std::make_tuple(x.src, x.dst, x.comm, x.ch, x.nvls, x.k)] = best;
    planned_ports.insert(std::make_tuple((uint32_t)best, (uint32_t)x.src, (uint32_t)x.dst));
    planned++;
  }
  uint64_t mx = 0;
  for (auto &l : load)
    mx = std::max(mx, l.second);
  std::cout << "sport plan: " << planned << " QPs between servers, most loaded link " << mx << " bytes" << std::endl;
}

// FIX-028: one line per QP of every connection: src dst comm channel nvls qp sport bytes (ordered by connection)
void write_connections() {
  if (conn_output_file.empty())
    return;
  FILE *f = fopen(conn_output_file.c_str(), "w");
  if (!f) {
    std::cerr << "cannot write CONN_OUTPUT_FILE " << conn_output_file << std::endl;
    return;
  }
  for (auto &it : conns)
    for (size_t k = 0; k < it.second.ports.size(); k++)
      fprintf(f, "%d %d %d %d %d %zu %u %lu\n", std::get<0>(it.first), std::get<1>(it.first), std::get<2>(it.first),
              std::get<3>(it.first), std::get<4>(it.first), k, (unsigned)it.second.ports[k], (unsigned long)it.second.bytes[k]);
  fclose(f);
}

int main1(string network_topo,string network_conf) {
  clock_t begint, endt;
  begint = clock();

  if (!ReadConf(network_topo,network_conf))
    return -1;
  SetConfig();
  SetupNetwork(qp_finish,send_finish);
  start_injected_flows();
  plan_sports();  // FIX-028: after the injected flows took their ports
  if (enable_monitor)
    schedule_monitor();

std::cout << "Running Simulation.\n";
  fflush(stdout);
  NS_LOG_INFO("Run Simulation.");

  endt = clock();
  return 0;
}
#endif