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

#ifndef __COMMON_H__
#define __COMMON_H__

#undef PGO_TRAINING
#define PATH_TO_PGO_CONFIG "path_to_pgo_config"

#include <fstream>
#include <iostream>
#include <time.h>
#include <unordered_map>

#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/error-model.h"
#include "ns3/global-route-manager.h"
#include "ns3/internet-module.h"
#include "ns3/ipv4-static-routing-helper.h"
#include "ns3/packet.h"
#include "ns3/point-to-point-helper.h"
#include "ns3/qbb-helper.h"

#include <ns3/rdma-client-helper.h>
#include <ns3/rdma-client.h>
#include <ns3/rdma-driver.h>
#include <ns3/rdma.h>
#include <ns3/sim-setting.h>
#include <ns3/switch-node.h>
#include <ns3/nvswitch-node.h>
#include <ns3/qbb-net-device.h>
#include <ns3/broadcom-egress-queue.h>
#include <atomic>
#include <cerrno>
#include <cstring>

using namespace ns3;
using namespace std;

NS_LOG_COMPONENT_DEFINE("GENERIC_SIMULATION");

uint32_t cc_mode = 1;
bool enable_qcn = true, use_dynamic_pfc_threshold = true;
uint32_t packet_payload_size = 1000, l2_chunk_size = 0, l2_ack_interval = 0;
double pause_time = 5, simulator_stop_time = 3.01;
std::string data_rate, link_delay, topology_file, flow_file, trace_file,
    trace_output_file;
std::string fct_output_file = "fct.txt";
std::string pfc_output_file = "pfc.txt";
std::string send_output_file = "send.txt";

double alpha_resume_interval = 55, rp_timer, ewma_gain = 1 / 16;
double rate_decrease_interval = 4;
uint32_t fast_recovery_times = 5;
std::string rate_ai, rate_hai, min_rate = "100Mb/s";
std::string dctcp_rate_ai = "1000Mb/s";

bool clamp_target_rate = false, l2_back_to_zero = false;
double error_rate_per_link = 0.0;
uint32_t has_win = 1;
uint32_t global_t = 1;
uint32_t mi_thresh = 5;
bool var_win = false, fast_react = true;
bool multi_rate = true;
bool sample_feedback = false;
double pint_log_base = 1.05;
double pint_prob = 1.0;
// FIX-011: ns-3 run number of all random streams; 1 is the ns-3 default
int64_t seed = 1;
// FIX-028: RC2 baselines on persistent connections (FIX-025). QPS_PER_CONNECTION: QPs per connection (NCCL_IB_QPS_PER_CONNECTION);
// QP_SPLIT 1: every message split evenly over them (NCCL_IB_SPLIT_DATA_ON_QPS=1), 0: messages take them in turn.
// SPORT_PLAN_FILE: sports chosen before the run for the connections listed (ideal sport assignment, a reference bound);
// CONN_OUTPUT_FILE: the connections of this run with their bytes, written at the end (the input of a plan).
uint32_t qps_per_conn = 1;
uint32_t qp_split = 1;
// FIX-029 (G5): PRIORITY_SCHED 1 sends the data of a smaller pg first, at NICs (among QPs) and switches (queues 1-7);
// 0 is the original round robin. COLL_PG: the pg of collective flows (injected flows carry theirs in FLOW_FILE).
uint32_t priority_sched = 0;
uint32_t coll_pg = 3;
// FIX-031: NIC_TOKEN_BUCKET 1 (default): QPs are paced by a token bucket holding one packet (the wait behind other
// QPs' packets is made up); 0: the next packet may start one gap after the last one's actual start (HPCC simulator).
uint32_t nic_token_bucket = 1;
// FIX-030 (RC3 framework-layer baselines): FW_SCHED 1 = ByteScheduler-style sender scheduling: every GPU releases its
// transfers (injected flows cut into FW_CHUNK_BYTES chunks; collective messages whole) by class priority (the flow's pg
// in FLOW_FILE, COLL_PG for collectives; smaller first), then in order of readiness, keeping at most FW_CREDIT_BYTES
// in flight; the network sees one priority (pg 3). FW_SCHED 2 = Sincronia-style coflow ordering (see entry.h).
uint32_t fw_sched = 0;
uint64_t fw_chunk = 1048576, fw_credit = 4194304;
std::string coflow_file;
std::string sinc_log_file;  // FIX-030: optional log of the coordinator's decisions (time, flow, coflow, rank, pg)
uint64_t fw_tick_ns = 1000;
std::string sport_plan_file, conn_output_file;
// FIX-010: explicit per-node RNG streams (stream + node id)
const int64_t ECN_STREAM_BASE = 1 << 20;
const int64_t PINT_SWITCH_STREAM_BASE = 2 << 20;
const int64_t PINT_NIC_STREAM_BASE = 3 << 20;
// FIX-013: link error models, stream + 2 * link index + direction
const int64_t ERROR_STREAM_BASE = 4 << 20;
// FIX-011: SEED 1 keeps the original ECMP seed (the switch id); other seeds map ids one-to-one
uint32_t ecmp_seed(uint32_t id) {
  return id ^ (uint32_t)((seed - 1) * 0x9E3779B9u);
}
double u_target = 0.95;
uint32_t int_multi = 1;
bool rate_bound = true;
int nic_total_pause_time =
    0; 

uint32_t ack_high_prio = 0;
uint64_t link_down_time = 0;
uint32_t link_down_A = 0, link_down_B = 0;

uint32_t enable_trace = 1;

uint32_t buffer_size = 16;
// FIX-017: when > 0, a switch's buffer is the sum of its port rates times this (MB per Tbps)
double buffer_mb_per_tbps = 0;

uint32_t node_num, switch_num, link_num, trace_num, nvswitch_num, gpus_per_server;
GPUType gpu_type;
std::vector<int>NVswitchs;

uint32_t qp_mon_interval = 100; 
uint32_t bw_mon_interval = 10000; 
uint32_t qlen_mon_interval = 10000; 
uint64_t mon_start = 0, mon_end = 2100000000;

string qlen_mon_file;
string bw_mon_file;
string rate_mon_file;
string cnp_mon_file;
string port_mon_file;
string meta_mon_file;
uint32_t enable_monitor = 0;
FILE* meta_output = nullptr;
int64_t qlen_last_tick = -1, bw_last_tick = -1, qp_last_tick = -1;
string total_flow_file = "/root/astra-sim/extern/network_backend/ns3-interface/simulation/monitor_output/";
FILE* total_flow_output = nullptr;

unordered_map<uint64_t, uint32_t> rate2kmax, rate2kmin;
unordered_map<uint64_t, double> rate2pmax;

std::ifstream topof, flowf, tracef;

NodeContainer n;

uint64_t nic_rate, nvlink_rate;

uint64_t maxRtt, maxBdp;

std::vector<Ipv4Address> serverAddress;

std::unordered_map<uint32_t, unordered_map<uint32_t, uint16_t>> portNumber;

struct Interface {
  uint32_t idx;
  bool up;
  uint64_t delay;
  uint64_t bw;

  Interface() : idx(0), up(false) {}
};
map<Ptr<Node>, map<Ptr<Node>, Interface>> nbr2if;
map<Ptr<Node>, map<Ptr<Node>, vector<Ptr<Node>>>> nextHop;
map<Ptr<Node>, map<Ptr<Node>, uint64_t>> pairDelay;
map<Ptr<Node>, map<Ptr<Node>, uint64_t>> pairTxDelay;
map<uint32_t, map<uint32_t, uint64_t>> pairBw;
map<Ptr<Node>, map<Ptr<Node>, uint64_t>> pairBdp;
map<uint32_t, map<uint32_t, uint64_t>> pairRtt;

struct FlowInput {
  uint32_t src, dst, pg, maxPacketCount, port, dport;
  double start_time;
  uint32_t idx;
};

FlowInput flow_input = {0};
uint32_t flow_num;
// FIX-014: point-to-point flows from FLOW_FILE, one per line: src dst pg dport size_bytes start_s
// FIX-020: a file that starts with "DAG <n>" has lines id src dst pg dport size_bytes start_s ndeps dep... delay_ns,
// id = line index. A flow with dependencies starts at max(start_s, last dependency's completion + delay_ns).
// A line with size 0 and src == dst is a barrier on that GPU: it sends nothing and completes when it would start,
// so that a computation can wait for many flows and release many flows with one dependency each.
struct InjectedFlow {
  uint32_t src, dst, pg, dport;
  uint64_t size;
  double start_s;
  std::vector<uint32_t> deps;
  uint64_t delay_ns = 0;
};
std::vector<InjectedFlow> injected_flows;
bool injected_dag = false;
Ipv4Address node_id_to_ip(uint32_t id) {
  return Ipv4Address(0x0b000001 + ((id / 256) * 0x00010000) +
                     ((id % 256) * 0x00000100));
}

uint32_t ip_to_node_id(Ipv4Address ip) { return (ip.Get() >> 8) & 0xffff; }

void get_pfc(FILE *fout, Ptr<QbbNetDevice> dev, uint32_t type) {
  fprintf(fout, "%lu,%u,%u,%u,%u\n", Simulator::Now().GetTimeStep(),
          dev->GetNode()->GetId(), dev->GetNode()->GetNodeType(),
          dev->GetIfIndex(), type);
  fflush(fout);
}

struct QlenDistribution {
  vector<uint32_t>
      cnt;

  void add(uint32_t qlen) {
    uint32_t kb = qlen / 1000;
    if (cnt.size() < kb + 1)
      cnt.resize(kb + 1);
    cnt[kb]++;
  }
};

FILE* open_output_file(const string &path, const char *what){
	FILE* f = fopen(path.c_str(), "w");
	if(f == nullptr){
		std::cerr << "cannot open " << what << " file '" << path << "': " << strerror(errno) << std::endl;
		exit(1);
	}
	return f;
}

// Monitors reschedule themselves, so without a limit a stalled workload would never let the event queue drain.
bool monitor_should_continue(uint32_t interval_us){
	return Simulator::Now() + MicroSeconds(interval_us) <= MicroSeconds(mon_end);
}
void monitor_qlen(FILE* qlen_output, NodeContainer *n){
	for (uint32_t i = 0; i < n->GetN(); i++){
		if(n->Get(i)->GetNodeType() == 1){
			Ptr<SwitchNode> sw = DynamicCast<SwitchNode>(n->Get(i));
			sw->PrintSwitchQlen(qlen_output);
		}else if(n->Get(i)->GetNodeType() == 2){
			Ptr<NVSwitchNode> sw = DynamicCast<NVSwitchNode>(n->Get(i));
			sw->PrintSwitchQlen(qlen_output);
		}
	}
	fflush(qlen_output);
	qlen_last_tick = Simulator::Now().GetTimeStep();
	if(monitor_should_continue(qlen_mon_interval))
		Simulator::Schedule(MicroSeconds(qlen_mon_interval), &monitor_qlen, qlen_output, n);
}
void monitor_bw(FILE* bw_output, NodeContainer *n){
	for (uint32_t i = 0; i < n->GetN(); i++){
		if(n->Get(i)->GetNodeType() == 1){
			Ptr<SwitchNode> sw = DynamicCast<SwitchNode>(n->Get(i));
			sw->PrintSwitchBw(bw_output, bw_mon_interval);
		}else if(n->Get(i)->GetNodeType() == 2){
			Ptr<NVSwitchNode> sw = DynamicCast<NVSwitchNode>(n->Get(i));
			sw->PrintSwitchBw(bw_output, bw_mon_interval);
		}else{
			Ptr<Node> host = n->Get(i);
			host->GetObject<RdmaDriver>()->m_rdma->PrintHostBW(bw_output, bw_mon_interval);
		}
	}
	fflush(bw_output);
	bw_last_tick = Simulator::Now().GetTimeStep();
	if(monitor_should_continue(bw_mon_interval))
		Simulator::Schedule(MicroSeconds(bw_mon_interval), &monitor_bw, bw_output, n);
}
// First bandwidth sample: only record the counters, so that the first row covers one interval and not everything since t=0.
void monitor_bw_start(FILE* bw_output, NodeContainer *n){
	for (uint32_t i = 0; i < n->GetN(); i++){
		if(n->Get(i)->GetNodeType() == 1){
			DynamicCast<SwitchNode>(n->Get(i))->ResetBwBaseline();
		}else if(n->Get(i)->GetNodeType() == 2){
			DynamicCast<NVSwitchNode>(n->Get(i))->ResetBwBaseline();
		}else{
			n->Get(i)->GetObject<RdmaDriver>()->m_rdma->ResetBwBaseline();
		}
	}
	bw_last_tick = Simulator::Now().GetTimeStep();
	if(monitor_should_continue(bw_mon_interval))
		Simulator::Schedule(MicroSeconds(bw_mon_interval), &monitor_bw, bw_output, n);
}
void monitor_qp_rate(FILE* rate_output, NodeContainer *n){
	for(uint32_t i = 0; i < n->GetN(); i++){
		if(n->Get(i)->GetNodeType() == 0){
			Ptr<Node> host = n->Get(i);
			host->GetObject<RdmaDriver>()->m_rdma->PrintQPRate(rate_output);
		}
	}
	fflush(rate_output);
	qp_last_tick = Simulator::Now().GetTimeStep();
	if(monitor_should_continue(qp_mon_interval))
		Simulator::Schedule(MicroSeconds(qp_mon_interval), &monitor_qp_rate, rate_output, n);
}
// Maps the node/port ids used by the monitor files to the links of the topology.
void write_port_map(){
	static const char* type_name[] = {"host", "switch", "nvswitch"};
	FILE* port_output = open_output_file(port_mon_file, "port map");
	fprintf(port_output, "node,port,peer,peer_port,rate_bps,delay_ns,kind\n");
	for(uint32_t i = 0; i < n.GetN(); i++){
		Ptr<Node> node = n.Get(i);
		for(uint32_t j = 1; j < node->GetNDevices(); j++){
			Ptr<QbbNetDevice> dev = DynamicCast<QbbNetDevice>(node->GetDevice(j));
			Ptr<QbbChannel> channel = DynamicCast<QbbChannel>(dev->GetChannel());
			Ptr<NetDevice> peer = channel->GetDevice(0) == dev ? channel->GetDevice(1) : channel->GetDevice(0);
			fprintf(port_output, "%u,%u,%u,%u,%lu,%ld,%s-%s\n", node->GetId(), j, peer->GetNode()->GetId(), peer->GetIfIndex(),
					dev->GetDataRate().GetBitRate(), channel->GetDelay().GetTimeStep(),
					type_name[node->GetNodeType()], type_name[peer->GetNode()->GetNodeType()]);
		}
	}
	fclose(port_output);
}
void schedule_monitor(){
	if(mon_end <= mon_start || qlen_mon_interval == 0 || bw_mon_interval == 0 || qp_mon_interval == 0){
		std::cerr << "invalid monitor setting: MON_END must be greater than MON_START and all intervals must be positive" << std::endl;
		exit(1);
	}
	meta_output = open_output_file(meta_mon_file, "monitor meta");
	write_port_map();

	FILE* qlen_output = open_output_file(qlen_mon_file, "queue monitor");
	fprintf(qlen_output, "time_ns,node,port,queue,qlen_bytes,port_bytes\n");
	fflush(qlen_output);
	Simulator::Schedule(MicroSeconds(mon_start), &monitor_qlen, qlen_output, &n);

	FILE* bw_output = open_output_file(bw_mon_file, "bandwidth monitor");
	fprintf(bw_output, "time_ns,node,port,bw_gbps\n");
	fflush(bw_output);
	Simulator::Schedule(MicroSeconds(mon_start), &monitor_bw_start, bw_output, &n);

	FILE* rate_output = open_output_file(rate_mon_file, "rate monitor");
	fprintf(rate_output, "time_ns,src,dst,sport,dport,size_bytes,rate_bps\n");
	fflush(rate_output);
	Simulator::Schedule(MicroSeconds(mon_start), &monitor_qp_rate, rate_output, &n);

	FILE* cnp_output = open_output_file(cnp_mon_file, "cnp monitor");
	fprintf(cnp_output, "time_ns,src,dst,sport,dport,size_bytes,cnp_total\n");
	fflush(cnp_output);
	for(uint32_t i = 0; i < n.GetN(); i++){
		if(n.Get(i)->GetNodeType() == 0 || n.Get(i)->GetNodeType() == 2)
			n.Get(i)->GetObject<RdmaDriver>()->m_rdma->m_cnp_output = cnp_output;
	}
}
// Records how the run ended and which time span the monitor files cover; analysis needs both.
void finish_monitor(const char* status){
	if(meta_output == nullptr)
		return;
	fprintf(meta_output, "key,value\nstatus,%s\nend_ns,%ld\n", status, Simulator::Now().GetTimeStep());
	fprintf(meta_output, "mon_start_ns,%ld\nmon_end_ns,%ld\n", MicroSeconds(mon_start).GetTimeStep(), MicroSeconds(mon_end).GetTimeStep());
	fprintf(meta_output, "qlen_interval_ns,%ld\nbw_interval_ns,%ld\nqp_interval_ns,%ld\n", MicroSeconds(qlen_mon_interval).GetTimeStep(), MicroSeconds(bw_mon_interval).GetTimeStep(), MicroSeconds(qp_mon_interval).GetTimeStep());
	fprintf(meta_output, "qlen_last_tick_ns,%ld\nbw_last_tick_ns,%ld\nqp_last_tick_ns,%ld\n", qlen_last_tick, bw_last_tick, qp_last_tick);
	fclose(meta_output);
	meta_output = nullptr;
}

void CalculateRoute(Ptr<Node> host) {
  vector<Ptr<Node>> q;
  map<Ptr<Node>, int> dis;
  map<Ptr<Node>, uint64_t> delay;
  map<Ptr<Node>, uint64_t> txDelay;
  map<Ptr<Node>, uint64_t> bw;
  q.push_back(host);
  dis[host] = 0;
  delay[host] = 0;
  txDelay[host] = 0;
  bw[host] = 0xfffffffffffffffflu;
  for (int i = 0; i < (int)q.size(); i++) {
    Ptr<Node> now = q[i];
    int d = dis[now];
    for (auto it = nbr2if[now].begin(); it != nbr2if[now].end(); it++) {
      if (!it->second.up)
        continue;
      Ptr<Node> next = it->first;  
      if (dis.find(next) == dis.end()) {
        dis[next] = d + 1;
        delay[next] = delay[now] + it->second.delay;
        txDelay[next] = txDelay[now] +
                        packet_payload_size * 1000000000lu * 8 / it->second.bw;
        bw[next] = std::min(bw[now], it->second.bw);
        if (next->GetNodeType() == 1 || next->GetNodeType() == 2) {
          q.push_back(next);
        }
          
      }
      bool via_nvswitch = false;
      if (d + 1 == dis[next]) {
        for(auto x : nextHop[next][host]) {
          if(x->GetNodeType() == 2) via_nvswitch = true;
        }
        if(via_nvswitch == false) {
          if(now->GetNodeType() == 2) {
            while(nextHop[next][host].size() != 0) 
            nextHop[next][host].pop_back();
          }
          nextHop[next][host].push_back(now);
        } else if(via_nvswitch == true && now->GetNodeType() == 2) {
          nextHop[next][host].push_back(now);
        }
        if(next->GetNodeType() == 0 && nextHop[next][now].size() == 0) {
          nextHop[next][now].push_back(now);
          pairBw[next->GetId()][now->GetId()] = pairBw[now->GetId()][next->GetId()] = it->second.bw;
        }
      }
    }
  }
  for (auto it : delay) {
    pairDelay[it.first][host] = it.second;
  }
  for (auto it : txDelay)
    pairTxDelay[it.first][host] = it.second;
  for (auto it : bw) {
    pairBw[it.first->GetId()][host->GetId()] = it.second;
  }
}

void CalculateRoutes(NodeContainer &n) {
  for (int i = 0; i < (int)n.GetN(); i++) {
    Ptr<Node> node = n.Get(i);
    if (node->GetNodeType() == 0)
      CalculateRoute(node);
  }
}

void SetRoutingEntries() {
  for (auto i = nextHop.begin(); i != nextHop.end(); i++) {
    Ptr<Node> node = i->first;
    auto &table = i->second;
    for (auto j = table.begin(); j != table.end(); j++) {
      Ptr<Node> dst = j->first;
      Ipv4Address dstAddr = dst->GetObject<Ipv4>()->GetAddress(1, 0).GetLocal();
      vector<Ptr<Node>> nexts = j->second;
      for (int k = 0; k < (int)nexts.size(); k++) {
        Ptr<Node> next = nexts[k];
        uint32_t interface = nbr2if[node][next].idx;
        if (node->GetNodeType() == 1) {
          DynamicCast<SwitchNode>(node)->AddTableEntry(dstAddr, interface);
        } else if(node->GetNodeType() == 2){
					DynamicCast<NVSwitchNode>(node)->AddTableEntry(dstAddr, interface);
          node->GetObject<RdmaDriver>()->m_rdma->AddTableEntry(dstAddr, interface, true);
				} else {
          bool is_nvswitch = false;
					if(next->GetNodeType() == 2){ 
						is_nvswitch = true;
					}
					node->GetObject<RdmaDriver>()->m_rdma->AddTableEntry(dstAddr, interface, is_nvswitch);
          if(next->GetId() == dst->GetId())  {
            node->GetObject<RdmaDriver>()->m_rdma->add_nvswitch(dst->GetId());
          }
        }
      }
    }
  }
}

void printRoutingEntries() {
  map<uint32_t, string> types;
  types[0] = "HOST";
  types[1] = "SWITCH";
  types[2] = "NVSWITCH";
  map<Ptr<Node>, map<Ptr<Node>, vector<pair<Ptr<Node>, uint32_t> >>> NVSwitch, NetSwitch, Host; 
  for (auto i = nextHop.begin(); i != nextHop.end(); i++) {
    Ptr<Node> src = i -> first;
    auto &table = i->second;
    for (auto j = table.begin(); j != table.end(); j++) { 
      Ptr<Node> dst = j->first;
      Ipv4Address dstAddr = dst->GetObject<Ipv4>()->GetAddress(1, 0).GetLocal();
      vector<Ptr<Node>> nexts = j->second;
      for (int k = 0; k < (int)nexts.size(); k++) {
        Ptr<Node> firstHop = nexts[k];
        uint32_t interface = nbr2if[src][firstHop].idx;
        if(src->GetNodeType() == 0) {
          Host[src][dst].push_back(pair<Ptr<Node>, uint32_t>(firstHop, interface));
        } else if(src->GetNodeType() == 1) {
          NetSwitch[src][dst].push_back(pair<Ptr<Node>, uint32_t>(firstHop, interface));
        } else if(src->GetNodeType() == 2) {
          NVSwitch[src][dst].push_back(pair<Ptr<Node>, uint32_t>(firstHop, interface));
        }
      }
    }
  }

  cout << "*********************    PRINT SWITCH ROUTING TABLE    *********************" << endl << endl << endl;
  for(auto it = NetSwitch.begin(); it != NetSwitch.end(); ++ it) {
    Ptr<Node> src = it -> first;
    auto table = it -> second;
    cout << "SWITCH: " << src->GetId() << "'s routing entries are as follows:" << endl;
    for(auto j = table.begin(); j != table.end(); ++ j) {
      Ptr<Node> dst = j -> first;
      auto entries = j -> second;
      for(auto k = entries.begin(); k != entries.end(); ++ k) {
        Ptr<Node> nextHop = k->first;
        uint32_t interface = k->second;
        cout << "To " << dst->GetId() << "[" << types[dst->GetNodeType()] << "] via " << nextHop->GetId() << "[" << types[nextHop->GetNodeType()] << "]" << " from port: " << interface << endl;
      }
    }
  } 

  cout << "*********************    PRINT NVSWITCH ROUTING TABLE    *********************" << endl  << endl << endl;
  for(auto it = NVSwitch.begin(); it != NVSwitch.end(); ++ it) {
    Ptr<Node> src = it -> first;
    auto table = it -> second;
    cout << "NVSWITCH: " << src->GetId() << "'s routing entries are as follows:" << endl;
    for(auto j = table.begin(); j != table.end(); ++ j) {
      Ptr<Node> dst = j -> first;
      auto entries = j -> second;
      for(auto k = entries.begin(); k != entries.end(); ++ k) {
        Ptr<Node> nextHop = k->first;
        uint32_t interface = k->second;
        cout << "To " << dst->GetId() << "[" << types[dst->GetNodeType()] << "] via " << nextHop->GetId() << "[" << types[nextHop->GetNodeType()] << "]" << " from port: " << interface << endl;
      }
    }
  } 

  cout << "*********************    HOST ROUTING TABLE    *********************" << endl << endl << endl;
  for(auto it = Host.begin(); it != Host.end(); ++ it) {
    Ptr<Node> src = it -> first;
    auto table = it -> second;
    cout << "HOST: " << src->GetId() << "'s routing entries are as follows:" << endl;
    for(auto j = table.begin(); j != table.end(); ++ j) {
      Ptr<Node> dst = j -> first;
      auto entries = j -> second;
      for(auto k = entries.begin(); k != entries.end(); ++ k) {
        Ptr<Node> nextHop = k->first;
        uint32_t interface = k->second;
        cout << "To " << dst->GetId() << "[" << types[dst->GetNodeType()] << "] via " << nextHop->GetId() << "[" << types[nextHop->GetNodeType()] << "]" << " from port: " << interface << endl;
      }
    }
  } 

}

bool validateRoutingEntries() {
  return false;
}

void TakeDownLink(NodeContainer n, Ptr<Node> a, Ptr<Node> b) {
  if (!nbr2if[a][b].up)
    return;
  nbr2if[a][b].up = nbr2if[b][a].up = false;
  nextHop.clear();
  CalculateRoutes(n);
	for (uint32_t i = 0; i < n.GetN(); i++){
		if (n.Get(i)->GetNodeType() == 1)
			DynamicCast<SwitchNode>(n.Get(i))->ClearTable();
		else if(n.Get(i)->GetNodeType() == 2)
			DynamicCast<NVSwitchNode>(n.Get(i))->ClearTable();
		else
			n.Get(i)->GetObject<RdmaDriver>()->m_rdma->ClearTable();
	}
  DynamicCast<QbbNetDevice>(a->GetDevice(nbr2if[a][b].idx))->TakeDown();
  DynamicCast<QbbNetDevice>(b->GetDevice(nbr2if[b][a].idx))->TakeDown();
  SetRoutingEntries();

  for (uint32_t i = 0; i < n.GetN(); i++) {
    if (n.Get(i)->GetNodeType() == 0)
      n.Get(i)->GetObject<RdmaDriver>()->m_rdma->RedistributeQp();
  }
}

// FIX-015: rate of the hosts' links to switches of the given type (1: NIC, 2: NVLink); the PFC
// threshold of a port faster than this is raised. Device 1 of a host is usually its NVLink.
uint64_t get_host_link_rate(NodeContainer &n, uint32_t peer_type) {
  uint64_t rate = 0;
  for (uint32_t i = 0; i < n.GetN(); i++) {
    if (n.Get(i)->GetNodeType() != 0)
      continue;
    for (auto &it : nbr2if[n.Get(i)]) {
      if (it.first->GetNodeType() != peer_type)
        continue;
      if (rate != 0 && it.second.bw != rate) {
        std::cerr << "hosts' links to node type " << peer_type << " have different rates: " << rate
                  << " and " << it.second.bw << std::endl;
        exit(-1);
      }
      rate = it.second.bw;
    }
  }
  return rate;
}

bool ReadConf(string network_topo,string network_conf) {

    std::ifstream conf;
    conf.open(network_conf);
    topology_file = network_topo;
    while (!conf.eof()) {
      std::string key;
      conf >> key;

      if (key.compare("ENABLE_QCN") == 0) {
        uint32_t v;
        conf >> v;
        enable_qcn = v;
      } else if (key.compare("USE_DYNAMIC_PFC_THRESHOLD") == 0) {
        uint32_t v;
        conf >> v;
        use_dynamic_pfc_threshold = v;
      } else if (key.compare("CLAMP_TARGET_RATE") == 0) {
        uint32_t v;
        conf >> v;
        clamp_target_rate = v;
      } else if (key.compare("PAUSE_TIME") == 0) {
        double v;
        conf >> v;
        pause_time = v;
      } else if (key.compare("DATA_RATE") == 0) {
        std::string v;
        conf >> v;
        data_rate = v;
      } else if (key.compare("LINK_DELAY") == 0) {
        std::string v;
        conf >> v;
        link_delay = v;
      } else if (key.compare("PACKET_PAYLOAD_SIZE") == 0) {
        uint32_t v;
        conf >> v;
        packet_payload_size = v;
      } else if (key.compare("L2_CHUNK_SIZE") == 0) {
        uint32_t v;
        conf >> v;
        l2_chunk_size = v;
      } else if (key.compare("L2_ACK_INTERVAL") == 0) {
        uint32_t v;
        conf >> v;
        l2_ack_interval = v;
      } else if (key.compare("L2_BACK_TO_ZERO") == 0) {
        uint32_t v;
        conf >> v;
        l2_back_to_zero = v;
      } else if (key.compare("FLOW_FILE") == 0) {
        std::string v;
        conf >> v;
        flow_file = v;
      } else if (key.compare("TRACE_FILE") == 0) {
        std::string v;
        conf >> v;
        trace_file = v;
      } else if (key.compare("TRACE_OUTPUT_FILE") == 0) {
        std::string v;
        conf >> v;
        trace_output_file = v;
      } else if (key.compare("SIMULATOR_STOP_TIME") == 0) {
        double v;
        conf >> v;
        simulator_stop_time = v;
      } else if (key.compare("ALPHA_RESUME_INTERVAL") == 0) {
        double v;
        conf >> v;
        alpha_resume_interval = v;
      } else if (key.compare("RP_TIMER") == 0) {
        double v;
        conf >> v;
        rp_timer = v;
      } else if (key.compare("EWMA_GAIN") == 0) {
        double v;
        conf >> v;
        ewma_gain = v;
      } else if (key.compare("FAST_RECOVERY_TIMES") == 0) {
        uint32_t v;
        conf >> v;
        fast_recovery_times = v;
      } else if (key.compare("RATE_AI") == 0) {
        std::string v;
        conf >> v;
        rate_ai = v;
      } else if (key.compare("RATE_HAI") == 0) {
        std::string v;
        conf >> v;
        rate_hai = v;
      } else if (key.compare("ERROR_RATE_PER_LINK") == 0) {
        double v;
        conf >> v;
        error_rate_per_link = v;
      } else if (key.compare("CC_MODE") == 0) {
        conf >> cc_mode;
      } else if (key.compare("RATE_DECREASE_INTERVAL") == 0) {
        double v;
        conf >> v;
        rate_decrease_interval = v;
      } else if (key.compare("MIN_RATE") == 0) {
        conf >> min_rate;
      } else if (key.compare("FCT_OUTPUT_FILE") == 0) {
        conf >> fct_output_file;
      } else if (key.compare("HAS_WIN") == 0) {
        conf >> has_win;
      } else if (key.compare("GLOBAL_T") == 0) {
        conf >> global_t;
        global_t = 1;
      } else if (key.compare("MI_THRESH") == 0) {
        conf >> mi_thresh;
      } else if (key.compare("VAR_WIN") == 0) {
        uint32_t v;
        conf >> v;
        var_win = v;
      } else if (key.compare("FAST_REACT") == 0) {
        uint32_t v;
        conf >> v;
        fast_react = v;
      } else if (key.compare("U_TARGET") == 0) {
        conf >> u_target;
      } else if (key.compare("INT_MULTI") == 0) {
        conf >> int_multi;
      } else if (key.compare("RATE_BOUND") == 0) {
        uint32_t v;
        conf >> v;
        rate_bound = v;
      } else if (key.compare("ACK_HIGH_PRIO") == 0) {
        conf >> ack_high_prio;
      } else if (key.compare("DCTCP_RATE_AI") == 0) {
        conf >> dctcp_rate_ai;
      } else if (key.compare("NIC_TOTAL_PAUSE_TIME") == 0) {
        conf >> nic_total_pause_time;
      } else if (key.compare("PFC_OUTPUT_FILE") == 0) {
        conf >> pfc_output_file;
      } else if (key.compare("LINK_DOWN") == 0) {
        conf >> link_down_time >> link_down_A >> link_down_B;
      } else if (key.compare("ENABLE_TRACE") == 0) {
        conf >> enable_trace;
      } else if (key.compare("KMAX_MAP") == 0) {
        int n_k;
        conf >> n_k;
        for (int i = 0; i < n_k; i++) {
          uint64_t rate;
          uint32_t k;
          conf >> rate >> k;
          rate2kmax[rate] = k;
        }
      } else if (key.compare("KMIN_MAP") == 0) {
        int n_k;
        conf >> n_k;
        for (int i = 0; i < n_k; i++) {
          uint64_t rate;
          uint32_t k;
          conf >> rate >> k;
          rate2kmin[rate] = k;
        }
      } else if (key.compare("PMAX_MAP") == 0) {
        int n_k;
        conf >> n_k;
        for (int i = 0; i < n_k; i++) {
          uint64_t rate;
          double p;
          conf >> rate >> p;
          rate2pmax[rate] = p;
        }
      } else if (key.compare("BUFFER_SIZE") == 0) {
        conf >> buffer_size;
      } else if (key.compare("BUFFER_MB_PER_TBPS") == 0) {
        conf >> buffer_mb_per_tbps;
      } else if (key.compare("QLEN_MON_FILE") == 0){
				conf >> qlen_mon_file;
			}else if(key.compare("BW_MON_FILE") == 0){
				conf >> bw_mon_file;
			}else if(key.compare("RATE_MON_FILE") == 0){
				conf >> rate_mon_file;
			}else if(key.compare("CNP_MON_FILE") == 0){
				conf >> cnp_mon_file;
			}else if(key.compare("PORT_MON_FILE") == 0){
				conf >> port_mon_file;
			}else if(key.compare("META_MON_FILE") == 0){
				conf >> meta_mon_file;
			}else if(key.compare("ENABLE_MONITOR") == 0){
				conf >> enable_monitor;
			}else if (key.compare("MON_START") == 0){
				conf >> mon_start;
			}else if (key.compare("MON_END") == 0){
				conf >> mon_end;
			}else if(key.compare("QP_MON_INTERVAL") == 0){
				conf >> qp_mon_interval;
			}else if(key.compare("BW_MON_INTERVAL") == 0){
				conf >> bw_mon_interval;
			}else if(key.compare("QLEN_MON_INTERVAL") == 0){
				conf >> qlen_mon_interval;
      } else if (key.compare("MULTI_RATE") == 0) {
        int v;
        conf >> v;
        multi_rate = v;
      } else if (key.compare("SAMPLE_FEEDBACK") == 0) {
        int v;
        conf >> v;
        sample_feedback = v;
      } else if (key.compare("PINT_LOG_BASE") == 0) {
        conf >> pint_log_base;
      } else if (key.compare("PINT_PROB") == 0) {
        conf >> pint_prob;
      } else if (key.compare("SEED") == 0) {
        conf >> seed;
      } else if (key.compare("QPS_PER_CONNECTION") == 0) {
        conf >> qps_per_conn;
      } else if (key.compare("QP_SPLIT") == 0) {
        conf >> qp_split;
      } else if (key.compare("PRIORITY_SCHED") == 0) {
        conf >> priority_sched;
      } else if (key.compare("COLL_PG") == 0) {
        conf >> coll_pg;
      } else if (key.compare("NIC_TOKEN_BUCKET") == 0) {
        conf >> nic_token_bucket;
      } else if (key.compare("FW_SCHED") == 0) {
        conf >> fw_sched;
      } else if (key.compare("FW_CHUNK_BYTES") == 0) {
        conf >> fw_chunk;
      } else if (key.compare("FW_CREDIT_BYTES") == 0) {
        conf >> fw_credit;
      } else if (key.compare("COFLOW_FILE") == 0) {
        conf >> coflow_file;
      } else if (key.compare("SINC_LOG_FILE") == 0) {
        conf >> sinc_log_file;
      } else if (key.compare("FW_TICK_NS") == 0) {
        conf >> fw_tick_ns;
      } else if (key.compare("SPORT_PLAN_FILE") == 0) {
        conf >> sport_plan_file;
      } else if (key.compare("CONN_OUTPUT_FILE") == 0) {
        conf >> conn_output_file;
      }
      fflush(stdout);
    }
    conf.close();
    return true;
}

void SetConfig() {
  bool dynamicth = use_dynamic_pfc_threshold;

  if (seed < 1) {
    std::cerr << "SEED must be a positive integer, got: " << seed << std::endl;
    exit(-1);
  }
  RngSeedManager::SetRun(seed);
  std::cout << "seed: " << seed << std::endl;
  if (fw_sched > 2 || fw_chunk == 0 || fw_credit == 0 || fw_tick_ns == 0 || (fw_sched == 2 && coflow_file.empty())) {
    std::cerr << "FW_SCHED must be 0-2, FW_CHUNK_BYTES, FW_CREDIT_BYTES and FW_TICK_NS positive; FW_SCHED 2 needs COFLOW_FILE" << std::endl;
    exit(-1);
  }
  if (fw_sched)
    std::cout << "framework scheduling: " << (fw_sched == 1 ? "ByteScheduler-style, chunk " + std::to_string(fw_chunk) +
              ", credit " + std::to_string(fw_credit) : "Sincronia-style, tick " + std::to_string(fw_tick_ns) + " ns") << std::endl;
  if (priority_sched > 1 || coll_pg < 1 || coll_pg > 7) {
    std::cerr << "PRIORITY_SCHED must be 0 or 1 and COLL_PG 1-7" << std::endl;
    exit(-1);
  }
  RdmaEgressQueue::s_strictPriority = priority_sched;  // FIX-029
  BEgressQueue::s_strictPriority = priority_sched;
  if (priority_sched || coll_pg != 3)
    std::cout << "priorities: " << (priority_sched ? "strict" : "round robin") << ", collective pg " << coll_pg << std::endl;
  if (nic_token_bucket > 1) {
    std::cerr << "NIC_TOKEN_BUCKET must be 0 or 1" << std::endl;
    exit(-1);
  }
  RdmaHw::s_tokenBucket = nic_token_bucket;  // FIX-031
  if (!nic_token_bucket)
    std::cout << "NIC pacing: gap from the last packet's actual start (NIC_TOKEN_BUCKET 0)" << std::endl;
  if (qps_per_conn < 1 || qps_per_conn > 256 || qp_split > 1) {
    std::cerr << "QPS_PER_CONNECTION must be 1-256 and QP_SPLIT 0 or 1" << std::endl;
    exit(-1);
  }
  if (qps_per_conn != 1 || qp_split != 1 || !sport_plan_file.empty())
    std::cout << "connections: " << qps_per_conn << " QPs, split " << qp_split
              << (sport_plan_file.empty() ? "" : ", sport plan " + sport_plan_file) << std::endl;

  Config::SetDefault("ns3::QbbNetDevice::PauseTime", UintegerValue(pause_time));
  Config::SetDefault("ns3::QbbNetDevice::QcnEnabled", BooleanValue(enable_qcn));
  Config::SetDefault("ns3::QbbNetDevice::DynamicThreshold",
                     BooleanValue(dynamicth));

  IntHop::multi = int_multi;
  if (cc_mode == 7) 
    IntHeader::mode = IntHeader::TS;
  else if (cc_mode == 3) 
    IntHeader::mode = IntHeader::NORMAL;
  else if (cc_mode == 10) 
    IntHeader::mode = IntHeader::PINT;
  else
    IntHeader::mode = IntHeader::NONE;

  if (cc_mode == 10) {
    Pint::set_log_base(pint_log_base);
    IntHeader::pint_bytes = Pint::get_n_bytes();
    printf("PINT bits: %d bytes: %d\n", Pint::get_n_bits(),
           Pint::get_n_bytes());
  }
}

// FIX-023: PFC headroom of a port. HPCC's rule, 3 x rate x link delay, ignores the packet size. After a pause is
// triggered, up to 2 x rate x delay plus about two maximum-size packets still arrive (the pause may wait behind a
// packet on the reverse link, the sender finishes the packet it is sending); on 25 ns NVLink with 4 KB packets the
// rule gave 27 KB and NVSwitch ports dropped packets under incast. Four packets cover that with margin. On the
// network ports of all S1 topologies (1 us links) the first term is larger, so their headroom does not change.
uint32_t pfc_headroom(uint64_t rate_bps, uint64_t delay_ns) {
  uint64_t packet = packet_payload_size + CustomHeader::GetStaticWholeHeaderSize();
  uint64_t hpcc = rate_bps * delay_ns / 8 / 1000000000 * 3;
  uint64_t inflight = rate_bps * delay_ns / 8 / 1000000000 * 2 + 4 * packet;
  return (uint32_t)std::max(hpcc, inflight);
}

void SetupNetwork(void (*qp_finish)(FILE *, Ptr<RdmaQueuePair>),void (*send_finish)(FILE *, Ptr<RdmaQueuePair>)) {

  topof.open(topology_file.c_str());
  flowf.open(flow_file.c_str());
  tracef.open(trace_file.c_str());
  string gpu_type_str;

  topof >> node_num >> gpus_per_server >> nvswitch_num >> switch_num >>
      link_num >> gpu_type_str;
  std::string first;
  bool dag = false;
  flow_num = 0;
  if (flowf >> first) {
    dag = first == "DAG";
    injected_dag = dag;
    if (dag)
      flowf >> flow_num;
    else
      flow_num = std::stoul(first);
  }
  for (uint32_t i = 0; i < flow_num; i++) {
    InjectedFlow f;
    uint32_t id = i, ndeps = 0;
    if (dag)
      flowf >> id;
    flowf >> f.src >> f.dst >> f.pg >> f.dport >> f.size >> f.start_s;
    if (dag) {
      flowf >> ndeps;
      for (uint32_t k = 0; k < ndeps && flowf; k++) {
        uint32_t d;
        flowf >> d;
        if (d >= i) {
          std::cerr << "FLOW_FILE flow " << i << " depends on " << d << ", which is not an earlier flow" << std::endl;
          exit(-1);
        }
        f.deps.push_back(d);
      }
      flowf >> f.delay_ns;
    }
    if (flowf && id != i) {
      std::cerr << "FLOW_FILE line " << i << " has id " << id << "; ids must be the line index" << std::endl;
      exit(-1);
    }
    injected_flows.push_back(f);
  }
  if (flow_num > 0 && !flowf) {
    std::cerr << "cannot read " << flow_num << " flows from " << flow_file << std::endl;
    exit(-1);
  }
  tracef >> trace_num;
  if(gpu_type_str == "A100"){
    gpu_type = GPUType::A100;
  } else if(gpu_type_str == "A800"){
    gpu_type = GPUType::A800;
  } else if(gpu_type_str == "H100"){
    gpu_type = GPUType::H100;
  } else if(gpu_type_str == "H800"){
    gpu_type = GPUType::H800;
  } else{
    gpu_type = GPUType::NONE;
  }

  std::vector<uint32_t> node_type(node_num, 0);
  for (uint32_t i = 0; i < nvswitch_num; i++) {
    uint32_t sid;
    topof >> sid;
    node_type[sid] = 2;
	}
	for (uint32_t i = 0; i < switch_num; i++)
	{
		uint32_t sid;
		topof >> sid;
		node_type[sid] = 1;
	}
	for (uint32_t i = 0; i < node_num; i++){
		if (node_type[i] == 0)
			n.Add(CreateObject<Node>());
		else if(node_type[i] == 1){
			Ptr<SwitchNode> sw = CreateObject<SwitchNode>();
			n.Add(sw);
			sw->SetAttribute("EcnEnabled", BooleanValue(enable_qcn));
		}else if(node_type[i] == 2){
			Ptr<NVSwitchNode> sw = CreateObject<NVSwitchNode>();
			n.Add(sw);
		}
	}

  NS_LOG_INFO("Create nodes.");
  InternetStackHelper internet;
  internet.Install(n);

  for (uint32_t i = 0; i < node_num; i++) {
    if (n.Get(i)->GetNodeType() == 0) {
      serverAddress.resize(i + 1);
      serverAddress[i] = node_id_to_ip(i);
    } else if(n.Get(i)->GetNodeType() == 2) {
      serverAddress.resize(i + 1);
      serverAddress[i] = node_id_to_ip(i);
    }
  }

  NS_LOG_INFO("Create channels.");

  FILE *pfc_file = open_output_file(pfc_output_file, "PFC output");
  fprintf(pfc_file, "time_ns,node,node_type,port,type\n");
  fflush(pfc_file);

  QbbHelper qbb;
  Ipv4AddressHelper ipv4;
  for (uint32_t i = 0; i < link_num; i++) {
    uint32_t src, dst;
    std::string data_rate, link_delay;
    double error_rate;
    topof >> src >> dst >> data_rate >> link_delay >> error_rate;
    Ptr<Node> snode = n.Get(src), dnode = n.Get(dst);
    
    qbb.SetDeviceAttribute("DataRate", StringValue(data_rate));
    qbb.SetChannelAttribute("Delay", StringValue(link_delay));

    fflush(stdout);

    NetDeviceContainer d = qbb.Install(snode, dnode);
    // FIX-013: each receiving device gets its own error model and RNG stream; the link's rate
    // overrides ERROR_RATE_PER_LINK, and rate 0 installs no model
    double rate = error_rate > 0 ? error_rate : error_rate_per_link;
    if (rate > 0) {
      for (uint32_t k = 0; k < 2; k++) {
        Ptr<UniformRandomVariable> uv = CreateObject<UniformRandomVariable>();
        uv->SetStream(ERROR_STREAM_BASE + 2 * i + k);
        Ptr<RateErrorModel> rem = CreateObject<RateErrorModel>();
        rem->SetRandomVariable(uv);
        rem->SetAttribute("ErrorRate", DoubleValue(rate));
        rem->SetAttribute("ErrorUnit", StringValue("ERROR_UNIT_PACKET"));
        DynamicCast<QbbNetDevice>(d.Get(k))->SetReceiveErrorModel(rem);
      }
    }
    if (snode->GetNodeType() == 0 || snode->GetNodeType() == 2) {
      Ptr<Ipv4> ipv4 = snode->GetObject<Ipv4>();
      ipv4->AddInterface(d.Get(0));
      ipv4->AddAddress(
          1, Ipv4InterfaceAddress(serverAddress[src], Ipv4Mask(0xff000000)));
    }
    if (dnode->GetNodeType() == 0 || dnode->GetNodeType() == 2) {
      Ptr<Ipv4> ipv4 = dnode->GetObject<Ipv4>();
      ipv4->AddInterface(d.Get(1));
      ipv4->AddAddress(
          1, Ipv4InterfaceAddress(serverAddress[dst], Ipv4Mask(0xff000000)));
    }

    nbr2if[snode][dnode].idx =
        DynamicCast<QbbNetDevice>(d.Get(0))->GetIfIndex();
    nbr2if[snode][dnode].up = true;
    nbr2if[snode][dnode].delay =
        DynamicCast<QbbChannel>(
            DynamicCast<QbbNetDevice>(d.Get(0))->GetChannel())
            ->GetDelay()
            .GetTimeStep();
    nbr2if[snode][dnode].bw =
        DynamicCast<QbbNetDevice>(d.Get(0))->GetDataRate().GetBitRate();
    nbr2if[dnode][snode].idx =
        DynamicCast<QbbNetDevice>(d.Get(1))->GetIfIndex();
    nbr2if[dnode][snode].up = true;
    nbr2if[dnode][snode].delay =
        DynamicCast<QbbChannel>(
            DynamicCast<QbbNetDevice>(d.Get(1))->GetChannel())
            ->GetDelay()
            .GetTimeStep();
    nbr2if[dnode][snode].bw =
        DynamicCast<QbbNetDevice>(d.Get(1))->GetDataRate().GetBitRate();

    char ipstring[16];
    sprintf(ipstring, "10.%d.%d.0", i / 254 + 1, i % 254 + 1);
    ipv4.SetBase(ipstring, "255.255.255.0");
    ipv4.Assign(d);

    DynamicCast<QbbNetDevice>(d.Get(0))->TraceConnectWithoutContext(
        "QbbPfc", MakeBoundCallback(&get_pfc, pfc_file,
                                    DynamicCast<QbbNetDevice>(d.Get(0))));
    DynamicCast<QbbNetDevice>(d.Get(1))->TraceConnectWithoutContext(
        "QbbPfc", MakeBoundCallback(&get_pfc, pfc_file,
                                    DynamicCast<QbbNetDevice>(d.Get(1))));
  }

  nic_rate = get_host_link_rate(n, 1);
  nvlink_rate = get_host_link_rate(n, 2);
  if (nic_rate == 0) {
    std::cerr << "no host is connected to a switch" << std::endl;
    exit(-1);
  }
  if (node_num >= ECN_STREAM_BASE) {
    std::cerr << "too many nodes for the per-node RNG streams: " << node_num << std::endl;
    exit(-1);
  }
  for (uint32_t i = 0; i < node_num; i++) {
    if (n.Get(i)->GetNodeType() == 1) {
      Ptr<SwitchNode> sw = DynamicCast<SwitchNode>(n.Get(i));
      uint32_t shift = 3; 

      for (uint32_t j = 1; j < sw->GetNDevices(); j++) {
        Ptr<QbbNetDevice> dev = DynamicCast<QbbNetDevice>(sw->GetDevice(j));
        uint64_t rate = dev->GetDataRate().GetBitRate();
        NS_ASSERT_MSG(rate2kmin.find(rate) != rate2kmin.end(),
                      "must set kmin for each link speed");
        NS_ASSERT_MSG(rate2kmax.find(rate) != rate2kmax.end(),
                      "must set kmax for each link speed");
        NS_ASSERT_MSG(rate2pmax.find(rate) != rate2pmax.end(),
                      "must set pmax for each link speed");
        sw->m_mmu->ConfigEcn(j, rate2kmin[rate], rate2kmax[rate],
                             rate2pmax[rate]);
        uint64_t delay = DynamicCast<QbbChannel>(dev->GetChannel())
                             ->GetDelay()
                             .GetTimeStep();
        uint32_t headroom = pfc_headroom(rate, delay);
        sw->m_mmu->ConfigHdrm(j, headroom);
        sw->m_mmu->pfc_a_shift[j] = shift;
        while (rate > nic_rate && sw->m_mmu->pfc_a_shift[j] > 0) {
          sw->m_mmu->pfc_a_shift[j]--;
          rate /= 2;
        }
      }
      sw->m_mmu->ConfigNPort(sw->GetNDevices() - 1);
      uint64_t switch_buffer = (uint64_t)buffer_size * 1024 * 1024;
      if (buffer_mb_per_tbps > 0) {
        double tbps = 0;
        for (uint32_t j = 1; j < sw->GetNDevices(); j++)
          tbps += DynamicCast<QbbNetDevice>(sw->GetDevice(j))->GetDataRate().GetBitRate() / 1e12;
        switch_buffer = (uint64_t)(tbps * buffer_mb_per_tbps * 1024 * 1024);
      }
      if (switch_buffer > UINT32_MAX) {
        std::cerr << "switch " << sw->GetId() << ": buffer of " << switch_buffer << " bytes does not fit the MMU" << std::endl;
        exit(-1);
      }
      sw->m_mmu->ConfigBufferSize(switch_buffer);
      sw->m_mmu->node_id = sw->GetId();
      sw->m_mmu->SetEcnStream(ECN_STREAM_BASE + sw->GetId());
      sw->SetPintStream(PINT_SWITCH_STREAM_BASE + sw->GetId());
      sw->SetEcmpSeed(ecmp_seed(sw->GetId()));
    } else if(n.Get(i)->GetNodeType() == 2){ 
			Ptr<NVSwitchNode> sw = DynamicCast<NVSwitchNode>(n.Get(i));
      uint32_t shift = 3; 
      for (uint32_t j = 1; j < sw->GetNDevices(); j++) {
        Ptr<QbbNetDevice> dev = DynamicCast<QbbNetDevice>(sw->GetDevice(j));
        uint64_t rate = dev->GetDataRate().GetBitRate();
        uint64_t delay = DynamicCast<QbbChannel>(dev->GetChannel())
                             ->GetDelay()
                             .GetTimeStep();
        uint32_t headroom = pfc_headroom(rate, delay);
        sw->m_mmu->ConfigHdrm(j, headroom);
        sw->m_mmu->pfc_a_shift[j] = shift;
        while (rate > nvlink_rate && sw->m_mmu->pfc_a_shift[j] > 0) {
          sw->m_mmu->pfc_a_shift[j]--;
          rate /= 2;
        }
      }
			sw->m_mmu->ConfigNPort(sw->GetNDevices()-1);
			sw->m_mmu->ConfigBufferSize(buffer_size* 1024 * 1024);
			sw->m_mmu->node_id = sw->GetId();
			sw->SetEcmpSeed(ecmp_seed(sw->GetId()));
		}
  }

#if ENABLE_QP
  FILE *fct_output = open_output_file(fct_output_file, "FCT output");
  FILE *send_output = open_output_file(send_output_file, "send output");
  for (uint32_t i = 0; i < node_num; i++) {
    if (n.Get(i)->GetNodeType() == 0 || n.Get(i)->GetNodeType() == 2) { 
      Ptr<RdmaHw> rdmaHw = CreateObject<RdmaHw>();
      rdmaHw->SetAttribute("ClampTargetRate", BooleanValue(clamp_target_rate));
      rdmaHw->SetAttribute("AlphaResumInterval",
                           DoubleValue(alpha_resume_interval));
      rdmaHw->SetAttribute("RPTimer", DoubleValue(rp_timer));
      rdmaHw->SetAttribute("FastRecoveryTimes",
                           UintegerValue(fast_recovery_times));
      rdmaHw->SetAttribute("EwmaGain", DoubleValue(ewma_gain));
      rdmaHw->SetAttribute("RateAI", DataRateValue(DataRate(rate_ai)));
      rdmaHw->SetAttribute("RateHAI", DataRateValue(DataRate(rate_hai)));
      rdmaHw->SetAttribute("L2BackToZero", BooleanValue(l2_back_to_zero));
      rdmaHw->SetAttribute("L2ChunkSize", UintegerValue(l2_chunk_size));
      rdmaHw->SetAttribute("L2AckInterval", UintegerValue(l2_ack_interval));
      rdmaHw->SetAttribute("CcMode", UintegerValue(cc_mode));
      rdmaHw->SetAttribute("RateDecreaseInterval",
                           DoubleValue(rate_decrease_interval));
      rdmaHw->SetAttribute("MinRate", DataRateValue(DataRate(min_rate)));
      rdmaHw->SetAttribute("Mtu", UintegerValue(packet_payload_size));
      rdmaHw->SetAttribute("MiThresh", UintegerValue(mi_thresh));
      rdmaHw->SetAttribute("VarWin", BooleanValue(var_win));
      rdmaHw->SetAttribute("FastReact", BooleanValue(fast_react));
      rdmaHw->SetAttribute("MultiRate", BooleanValue(multi_rate));
      rdmaHw->SetAttribute("SampleFeedback", BooleanValue(sample_feedback));
      rdmaHw->SetAttribute("TargetUtil", DoubleValue(u_target));
      rdmaHw->SetAttribute("RateBound", BooleanValue(rate_bound));
      rdmaHw->SetAttribute("DctcpRateAI",
                           DataRateValue(DataRate(dctcp_rate_ai)));
      rdmaHw->SetAttribute("GPUsPerServer", UintegerValue(gpus_per_server));
      rdmaHw->SetPintSmplThresh(pint_prob);
      rdmaHw->SetPintStream(PINT_NIC_STREAM_BASE + i);
      rdmaHw->SetAttribute("TotalPauseTimes",
                           UintegerValue(nic_total_pause_time));
      Ptr<RdmaDriver> rdma = CreateObject<RdmaDriver>();
      Ptr<Node> node = n.Get(i);
      rdma->SetNode(node);
      rdma->SetRdmaHw(rdmaHw);

      node->AggregateObject(rdma);
      rdma->Init();
      rdma->TraceConnectWithoutContext(
          "QpComplete", MakeBoundCallback(qp_finish, fct_output));
      rdma->TraceConnectWithoutContext("SendComplete",MakeBoundCallback(send_finish,send_output));
    }
  }
#endif

  if (ack_high_prio)
    RdmaEgressQueue::ack_q_idx = 0;
  else
    RdmaEgressQueue::ack_q_idx = 3;

  CalculateRoutes(n);
  SetRoutingEntries();

  maxRtt = maxBdp = 0;
  for (uint32_t i = 0; i < node_num; i++) {
    if (n.Get(i)->GetNodeType() != 0)
      continue;
    for (uint32_t j = 0; j < node_num; j++) {
      if (n.Get(j)->GetNodeType() != 0)
        continue;
      uint64_t delay = pairDelay[n.Get(i)][n.Get(j)];
      uint64_t txDelay = pairTxDelay[n.Get(i)][n.Get(j)];
      uint64_t rtt = delay * 2 + txDelay;
      uint64_t bw = pairBw[i][j];
      uint64_t bdp = rtt * bw / 1000000000 / 8;
      pairBdp[n.Get(i)][n.Get(j)] = bdp;
      pairRtt[i][j] = rtt;
      if (bdp > maxBdp)
        maxBdp = bdp;
      if (rtt > maxRtt)
        maxRtt = rtt;
    }
  }
  printf("maxRtt=%lu maxBdp=%lu\n", maxRtt, maxBdp);

  for (uint32_t i = 0; i < node_num; i++) {
    if (n.Get(i)->GetNodeType() == 1) { 
      Ptr<SwitchNode> sw = DynamicCast<SwitchNode>(n.Get(i));
      sw->SetAttribute("CcMode", UintegerValue(cc_mode));
      sw->SetAttribute("MaxRtt", UintegerValue(maxRtt));
    }
  }

  NodeContainer trace_nodes;
  for (uint32_t i = 0; i < trace_num; i++) {
    uint32_t nid;
    tracef >> nid;
    if (nid >= n.GetN()) {
      continue;
    }
    trace_nodes = NodeContainer(trace_nodes, n.Get(nid));
  }

  FILE *trace_output = open_output_file(trace_output_file, "trace output");
  if (enable_trace)
    qbb.EnableTracing(trace_output, trace_nodes);

  {
    SimSetting sim_setting;
    for (auto i : nbr2if) {
      for (auto j : i.second) {
        uint16_t node = i.first->GetId();
        uint8_t intf = j.second.idx;
        uint64_t bps =
            DynamicCast<QbbNetDevice>(i.first->GetDevice(j.second.idx))
                ->GetDataRate()
                .GetBitRate();
        sim_setting.port_speed[node][intf] = bps;
      }
    }
    sim_setting.win = maxBdp;
    sim_setting.Serialize(trace_output);
  }

  NS_LOG_INFO("Create Applications.");

  Time interPacketInterval = Seconds(0.0000005 / 2);
  for (uint32_t i = 0; i < node_num; i++) {
    if (n.Get(i)->GetNodeType() == 0 || n.Get(i)->GetNodeType() == 2)
      for (uint32_t j = 0; j < node_num; j++) {
        if (n.Get(j)->GetNodeType() == 0 || n.Get(j)->GetNodeType() == 2)
          portNumber[i][j] = 10000; 
      }
  }
  flow_input.idx = -1;

  topof.close();
  tracef.close();

  if (link_down_time > 0) {
    Simulator::Schedule(Seconds(2) + MicroSeconds(link_down_time),
                        &TakeDownLink, n, n.Get(link_down_A),
                        n.Get(link_down_B));
  }
}
#endif
