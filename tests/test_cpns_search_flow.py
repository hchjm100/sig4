#!/usr/bin/env python3
"""Exercise the production CPNS retry controller with a simulated tree backend.

The controller and the selection code up to its first random draw are extracted
from gwalk.cc so this checks the actual call sites, retry queues, and early return.
MPI communication itself is not simulated; validate it on the target cluster.
"""
from pathlib import Path
import os
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
source = (ROOT / "src/gravtree/gwalk.cc").read_text()
selection_start = source.index("bool gwalk::sidm_scat_modified_vogels(")
selection_end = source.index("    // Generate a random number", selection_start)
selection = source[selection_start:selection_end].replace("gwalk::", "TestSearch::", 1)
declaration = selection[:selection.index(" {")].replace("TestSearch::", "") + ";"
controller_start = source.index("    // Search radii are temporary, per-bullet values.")
controller_end = source.index("    MPI_Allreduce(MPI_IN_PLACE, &max_ncycles", controller_start)
controller = source[controller_start:controller_end]

support = r'''
#include "src/sidm/cpns_neighbors.h"
#include <cassert>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

using MyIDType = unsigned long long;
using MyFloat = double;
using integertime = long long;
struct IDValue { MyIDType value; MyIDType get() const { return value; } };
struct particle_data { IDValue ID; double IntPos[3]; double Vel[3]; double Hsml; };
struct Particles {
    std::vector<particle_data> P;
    double RegionLen = 1;
    void nearest_image_intpos_to_pos(const double *a, const double *b, double *out) {
        for (int i=0;i<3;++i) out[i]=a[i]-b[i];
    }
};
struct ngbdata_sidm_grav { double IntPos[3]; int id; bool remote; };
struct Candidate { double dr; ngbdata_sidm_grav *data; };
struct pinfo { int bullet; const double *intpos; const double *bulletVel; int timeBinGrav; double typicalDist; };
struct scatter_part_data {};
struct workstack_data { int Target, Node, ShmRank, MinTopLeafNode; };
struct gravnode { bool cannot_be_opened_locally; };
struct Domain {
    int ThisTask=0, NTopnodes=1, Communicator=0;
    template<class... Args> void mpi_printf(const char*,Args...) {}
};
struct { int Island_ThisTask=0; } Shmem;
enum { TREE_MIN_WORKSTACK_SIZE=32, TREE_NUM_BEFORE_NODESPLIT=1,
       NODE_TYPE_LOCAL_NODE=0, FETCH_SDIM=0 };
#define TIMER_START(x) ((void)0)
#define TIMER_STOP(x) ((void)0)
int barriers=0;
void MPI_Barrier(int) { ++barriers; }
template<class... Args> void Terminate(const char *message,Args...) { throw std::runtime_error(message); }
bool compare_workstack(const workstack_data&a,const workstack_data&b) { return a.Target<b.Target; }
template<class It,class Compare> void mycxxsort(It first,It last,Compare compare) { std::sort(first,last,compare); }

class TestSearch {
public:
    Particles particles;
    Particles *Tp=&particles;
    Domain domain;
    Domain *D=&domain;
    workstack_data WorkStack[1024];
    int NumOnWorkStack=0, NewOnWorkStack=0, NumOnFetchStack=0;
    int MaxOnWorkStack=128, MaxOnFetchStack=128;
    int AllocWorkStackBaseLow=128, AllocWorkStackBaseHigh=512;
    int MaxPart=10000;
    std::vector<std::vector<ngbdata_sidm_grav>> clouds;
    std::vector<int> draws, walks;
    std::vector<bool> cached;
    std::vector<gravnode> nodes;
    std::vector<double> finalRadius;
    std::vector<int> active;
    int statsCount=0, scatterCalls=0;
    long long retries=0;
    void addBullet(double initialRadius,bool remote,int available=100) {
        int t=particles.P.size();
        particles.P.push_back({{static_cast<MyIDType>(t+1)},{0,0,0},{0,0,0},initialRadius});
        clouds.push_back({});
        for(int i=1;i<=available;++i)
            clouds.back().push_back({{0.005*i,0,0},i,remote && i%2==0});
        draws.push_back(0); walks.push_back(0); cached.push_back(false);
        nodes.push_back({true}); finalRadius.push_back(0); active.push_back(t);
    }
    int get_pinfo(int target,pinfo &p,bool,bool,double&,double&,int&,int&) {
        auto &bullet=Tp->P[target];
        p={target,bullet.IntPos,bullet.Vel,1,bullet.Hsml};
        return 0;
    }
    void sidm_walk_grav(pinfo&p,int target,int,int,int,int,int,int,
                       std::vector<ngbdata_sidm_grav>&list,
                       std::unordered_map<MyIDType,std::vector<ngbdata_sidm_grav>>&delayed) {
        ++walks[target];
        bool pending=false;
        for(const auto&n:clouds[target]) {
            if(n.IntPos[0]>p.typicalDist) continue;
            if(n.remote && !cached[target]) pending=true;
            else list.push_back(n);
        }
        if(pending) {
            delayed[Tp->P[target].ID.get()]=list;
            WorkStack[NumOnWorkStack+NewOnWorkStack++]={target,MaxPart+1+target,0,0};
            ++NumOnFetchStack;
        }
    }
    gravnode *get_nodep(int no,int) { return &nodes[no-MaxPart-1]; }
    void sidm_gwalk_open_node(pinfo&p,int target,int,gravnode*,int,int,
                             std::vector<ngbdata_sidm_grav>&list,
                             std::unordered_map<MyIDType,std::vector<ngbdata_sidm_grav>>&delayed) {
        for(const auto&n:clouds[target]) if(n.remote && n.IntPos[0]<=p.typicalDist) {
            list.push_back(n);
            delayed.at(Tp->P[target].ID.get()).push_back(n);
        }
    }
    void tree_fetch_foreign_nodes(int) {
        for(std::size_t i=0;i<nodes.size();++i) { nodes[i].cannot_be_opened_locally=false; cached[i]=true; }
    }
    template<class... Args> void calScatterVogelsAlg(Args&&...) {
        assert(barriers>0);
        for(int target:active) assert(draws[target]==1);
        ++scatterCalls;
    }
    SELECTION_DECLARATION
    void run() {
        for(int target:active) WorkStack[NumOnWorkStack++]={target,MaxPart,0,MaxPart+1};
        std::unordered_map<MyIDType,std::vector<ngbdata_sidm_grav>> bulletWithFetchedNgbsMap;
        std::unordered_map<MyIDType,int> bulletIDToIdxMap;
        std::unordered_map<MyIDType,scatter_part_data> scatterMemo;
        std::vector<ngbdata_sidm_grav> vecNgbSIDM;
        bool useVogelsAlg=true,useAdpSmLSIDM=true,useProbConstraint=false;
        bool useVelDependentCrossSection=false,useRutherfordSCTIDependCroSec=false;
        bool calMaxSigmaVrInfo=false,useSameRandInAlgo=false,allowMultiScatter=false;
        int maxDetermineNgbNum=38,max_ncycles=0,npnz=0,totNumAdpFSLGrav=0,totNumFSLGrav=0,totscat=0;
        long long sumMaxVrSortedNgbIndex=0,sumNumMaxVrSortedNgb=0,sumMaxSigmaVrSortedNgbIndex=0;
        long long sumIndex4SelectedScatNgb=0,sumCount4SelectedScatNgb=0,totngbn=0,totProbGrt1=0;
        double MaxProbConstraint=1,fixed_sigma_m=1,sigma_m0=1,w_cs=1,pos4scNgbFac=1;
        double sumKernelSize4SortedNgb=0,totAdpFSLGrav=0,totFSLGrav=0,forceSftLen=0;
        double totSml=0,totProbConstraint=0,totDiffEgy=0,totDiffMtm=0,tolerateMultiScFac=0;
        std::unordered_set<MyIDType> nonActivePScaMemo;
        std::vector<int> vecResExpFetchGrav;
        PRODUCTION_CONTROLLER
        statsCount=npnz; retries=sidmSearchExpansions;
    }
};
'''

selection += r'''
    // The first random draw is represented by this counter. Reaching it means
    // the actual production prefix accepted a complete set of distinct entries.
    std::unordered_set<int> unique;
    for(const auto&c:vecNgbNew) unique.insert(c.data->id);
    assert(unique.size()==38);
    ++draws[pdat.bullet];
    finalRadius[pdat.bullet]=smoothingLenProb;
    return true;
}
'''
main = r'''
int main() {
    for(bool remote:{false,true}) {
        TestSearch test;
        test.addBullet(0.3,remote);  // Already complete.
        test.addBullet(0.01,remote); // Requires several larger searches.
        test.run();
        assert(test.statsCount==2 && test.scatterCalls==1 && test.retries>1);
        assert(test.walks[0]==1 && test.walks[1]>1);
        assert(test.draws[0]==1 && test.draws[1]==1);
        for(double radius:test.finalRadius) assert(std::abs(radius-0.19)<1e-12);
        assert(test.Tp->P[1].Hsml==0.01);
    }
    { TestSearch empty; empty.run(); assert(empty.statsCount==0 && empty.scatterCalls==1); }
    { TestSearch shortfall; shortfall.addBullet(0.01,true,10);
      bool failed=false;
      try { shortfall.run(); } catch(const std::runtime_error&) { failed=true; }
      assert(failed && shortfall.draws[0]==0 && shortfall.scatterCalls==0);
    }
    std::cout << "Production CPNS search-flow tests passed (simulated tree backend)\n";
}
'''
program = support.replace("SELECTION_DECLARATION", declaration).replace("PRODUCTION_CONTROLLER", controller)
program += selection + main
with tempfile.TemporaryDirectory(prefix="sig4-cpns-test-") as directory:
    cpp = Path(directory) / "test.cc"
    binary = Path(directory) / "test"
    cpp.write_text(program)
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    subprocess.run(compiler + ["-std=c++11", "-O2", "-I", str(ROOT), str(cpp), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
