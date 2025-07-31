/*******************************************************************************
 * \copyright   This file is part of the GADGET4 N-body/SPH code developed
 * \copyright   by Volker Springel. Copyright (C) 2014-2020 by Volker Springel
 * \copyright   (vspringel@mpa-garching.mpg.de) and all contributing authors.
 *******************************************************************************/

/*! \file  gwalk.h
 *
 *  \brief defines a class for walking the gravitational tree
 */

#ifndef GRAVTREE_WALK_H
#define GRAVTREE_WALK_H

#include "gadgetconfig.h"

#include <vector>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <tuple>      // std::forward_as_tuple
#include <utility>    // std::piecewise_construct
#include <algorithm>   // std::copy_n, min ...
#include <cstdint>     // std::uint32_t / uint64_t

#include "../mpi_utils/shared_mem_handler.h"

#define MAX_NGBS_SIDM_GRAV 5000000
#define PRE_ALLOCATE_STORAGE_SIDM 5000000
#define COMPUTE_WK_AND_DWK 0

class gwalk : public gravtree<simparticles>
{
 public:
  void gravity_tree(int timebin, int &totscat);
  void initParams4AdpFSLGrav(bool &useAdpFSLGrav);
  void grav_tree_sidm(int &totscat);
  void initParams4ActPtlSIDM(bool &useActivePtl);
  void initParams4AdpSMLSIDM(bool &useAdpSmLSIDM, bool &useActivePtlNgbFind, double &DesNumNgbSIDM, double &NgbNumGtr38,
                             double &MaxNumNgbDeviationSIDM);
  void initParams4AdpFSL(bool &calFSLByUpdateNum, bool &useActFSLFind, bool &useEstimateFSL, int &nbins4rs,
                         int &updateFSLIntervalSIDM, double &lowerThresholdUpdateExpoFactor,
                         double &upperThresholdUpdateExpoFactor, double &intervalUpdateExpoFactor,
                         double &less1timesInterval4EneDiffFactor, double &greater1timesInterval4EneDiffFactor,
                         int &skipNumTiStepBegin);
  void initParams4CrossSectionAndMultiSc(double &fixed_sigma_m, bool &allowMultiScatter, double &tolerateMultiScFac,
                                         bool &useTimeDependentCrossSection, double &sigma_m0, double &w_cs,
                                         bool &useRutherfordSCTIDependCroSec, bool &useMollerSCTIDependCroSec);
  void grav_tree_sidm2(int &totscat);
  void getWorkStackGrav(workstack_data *WorkStack, int &NumOnWorkStack, int &ncount, bool sidmCount);
  void getWorkStackGravSIDM(workstack_data *WorkStack, int &NumOnWorkStack, int &ncount, bool sidmCount,
                            bool useActivePtl);
  void get_rand_list(int *randList, int tot);
  void check_rand_list(int *randList, int tot);
  void calSmlSIDM(int *targetlist, int ntarget, double DesNumNgbSIDM, double MaxNumNgbDeviationSIDM, bool useActivePtl);
  void calFSLSIDM(int *targetlist, int ntarget, bool useActFSLFind, int updateFSLIntervalSIDM, bool useEstimateFSL,
                  double lowerThresholdUpdateExpoFactor, double upperThresholdUpdateExpoFactor,
                  double intervalUpdateExpoFactor, double less1timesInterval4EneDiffFactor,
                  double greater1timesInterval4EneDiffFactor, int skipNumTiStepBegin, int nbins4rs);
  void calFSLByEneDiffSIDM(int updateFSLIntervalSIDM, double lowerThresholdUpdateExpoFactor,
                           double upperThresholdUpdateExpoFactor, double less1timesInterval4EneDiffFactor,
                           double greater1timesInterval4EneDiffFactor);
  double calFactorEneDiffFSLSIDM(double relaEneChange, double timesInterval4EneDiffFactor);
  void calCurPEKEForFSL(double &curPE, double &curKE);
  double cal_softening_length(double rs, double c, std::size_t Ntot);

 private:
  long long interactioncountPP;
  long long interactioncountPN;

  MyReal theta2;
  MyReal thetamax2;
  MyReal errTolForceAcc;

#ifdef PRESERVE_SHMEM_BINARY_INVARIANCE
  bool skip_actual_force_computation;
#endif

  struct pinfo
  {
    MyIntPosType *intpos;
    MyReal aold;
    MyReal h_i;
    int Type;                   /* flags particle type.  0=gas, 1=halo, 2=disk, 3=bulge, 4=stars, 5=bndry */
#if NSOFTCLASSES > 1
    int SofteningClass;
#endif
#if defined(PMGRID) && defined(PLACEHIGHRESREGION)
    int InsideOutsideFlag;
#endif

    vector<MyFloat> *acc;
    MyFloat *pot;
    int *GravCost;

    int bullet;
    int idx_pre;                  /* only use for index(active + non active) in treepoint particles */
    int numngb;
    MyFloat *bulletVel;
    MyDouble mass;          /* particle mass */
    signed char timeBinGrav;
    double typicalDist;     /* force softening length or adaptive smoothing length */
    int parType;            /* particle type, e.g. NODE_TYPE_LOCAL_PARTICLE, NODE_TYPE_TREEPOINT_PARTICLE */
    int foreignTask;

    int numngbSml;
    MyIntPosType *searchcenter;
    MyIntPosType search_min[3], search_range[3];
    MyIntPosType inthsml;
    MyNgbTreeFloat hsml;
    MyNgbTreeFloat hsml2;
  };

  inline void getPinfoTreePtl(pinfo &pdat, const char jtype, const int no, int shmrank) {

      if(jtype == NODE_TYPE_LOCAL_PARTICLE)
      {
          particle_data *P = get_Pp(no, shmrank);

          if (P->getType() != 1) {
              Terminate("SIDM-Grav: P->getType()(%d) != 1", P->getType());
          }
          pdat.parType = NODE_TYPE_LOCAL_PARTICLE;
          pdat.bullet = no;
          pdat.intpos = P->IntPos;
          pdat.Type = P->getType();
          pdat.GravCost = &P->GravCost;
          pdat.bulletVel = P->Vel;
          pdat.mass = P->getMass();
          pdat.timeBinGrav = P->getTimeBinGrav();
          if (All.ForceSoftening[P->getSofteningClass()] <= 0) {
              Terminate(
                      "!!! SIDM: All.ForceSoftening[Tp->P[i].getSofteningClass()] <= 0, ForceSoftLen= %g, SoftType= %d, jtype: %d",
                      All.ForceSoftening[P->getSofteningClass()], P->getSofteningClass(), jtype);
          }
          pdat.typicalDist = All.ForceSoftening[P->getSofteningClass()];
      }
      else if(jtype == NODE_TYPE_TREEPOINT_PARTICLE)
      {
          int n = no - ImportedNodeOffset;

          if (Points[n].Type != 1) {
              Terminate("SIDM-WARN: Points[n].Type(%d) != 1", Points[n].Type);
          }
          pdat.parType = NODE_TYPE_TREEPOINT_PARTICLE;
          pdat.intpos = Points[n].IntPos;
          pdat.Type = Points[n].Type;
          int idx  = ResultIndexList[n];
          pdat.GravCost = &ResultsActiveImported[idx].GravCost;
          pdat.bullet = idx;
          pdat.idx_pre = n;
          pdat.bulletVel = Points[n].Vel;
          pdat.mass = Points[n].Mass;
          pdat.timeBinGrav = Points[n].TimeBinGrav;
          pdat.foreignTask = Points[n].foreignTask;
          if (All.ForceSoftening[Points[n].SofteningLengthClass] <= 0) {
              Terminate(
                      "!!! SIDM: All.ForceSoftening[Points[n].SofteningLengthClass] <= 0, ForceSoftLen= %g, SoftType= %d, jtype: %d",
                      All.ForceSoftening[Points[n].SofteningLengthClass], Points[n].SofteningLengthClass, jtype);
          }
          pdat.typicalDist = All.ForceSoftening[Points[n].SofteningLengthClass];
      }
      else if (jtype == NODE_TYPE_FETCHED_PARTICLE)
      {
          Terminate("SIDM-WARN: Shouldn't appear NODE_TYPE_FETCHED_PARTICLE for CURRENT setting\n");
      } else {
          Terminate("SIDM-WARN: illegal jtype: %d\n", jtype);
      }
  }

  inline int get_pinfo(int i, pinfo &pdat, bool useAdpSmLSIDM, bool useAdpFSLGrav,
                       double &totAdpFSLGrav, double &totFSLGrav, int &totNumAdpFSLGrav, int &totNumFSLGrav)
  {
    int ptype;

    if(i < Tp->NumPart)
      {
        ptype = NODE_TYPE_LOCAL_PARTICLE;
        pdat.parType = NODE_TYPE_LOCAL_PARTICLE;

        pdat.intpos = Tp->P[i].IntPos;

        pdat.Type = Tp->P[i].getType();
#if NSOFTCLASSES > 1
        pdat.SofteningClass = Tp->P[i].getSofteningClass();
#endif
        pdat.aold = Tp->P[i].OldAcc;
#if defined(PMGRID) && defined(PLACEHIGHRESREGION)
        pdat.InsideOutsideFlag = Tp->P[i].InsideOutsideFlag;
#endif

        pdat.acc = &Tp->P[i].GravAccel;
#ifdef EVALPOTENTIAL
        pdat.pot = &Tp->P[i].Potential;
#endif
        pdat.GravCost = &Tp->P[i].GravCost;

        pdat.bullet = i;
        pdat.bulletVel = Tp->P[i].Vel;
        pdat.mass = Tp->P[i].getMass();
        pdat.numngb = 0;
        pdat.timeBinGrav = Tp->P[i].getTimeBinGrav();
        if (Tp->P[i].getType() != 1) {
            Terminate("SIDM: Tp->P[i].getType() != 1");
        }
        if (All.ForceSoftening[Tp->P[i].getSofteningClass()] <= 0) {
            Terminate("--- SIDM: All.ForceSoftening[Tp->P[i].getSofteningClass()] <= 0, ForceSoftLen=%g, SoftType=%d",
                      All.ForceSoftening[Tp->P[i].getSofteningClass()], Tp->P[i].getSofteningClass());
        }
        if (useAdpSmLSIDM) {
            MyFloat hsml = Tp->P[i].Hsml;
            if (hsml <= 0) Terminate("SIDM: hsml <= 0");
            pdat.typicalDist = hsml;
        } else {
            pdat.typicalDist = All.ForceSoftening[Tp->P[i].getSofteningClass()];
        }

        pdat.searchcenter = Tp->P[i].IntPos;
        pdat.hsml         = Tp->P[i].Hsml;
        pdat.hsml2        = pdat.hsml * pdat.hsml;
        pdat.inthsml      = pdat.hsml * Tp->FacCoordToInt;

        for(int i = 0; i < 3; i++)
        {
            pdat.search_min[i]   = pdat.searchcenter[i] - pdat.inthsml;
            pdat.search_range[i] = pdat.inthsml + pdat.inthsml;
        }

        pdat.numngbSml = 0;
      }
    else
      {
        ptype = NODE_TYPE_TREEPOINT_PARTICLE;
        pdat.parType = NODE_TYPE_TREEPOINT_PARTICLE;

        int n = i - ImportedNodeOffset;

        pdat.intpos = Points[n].IntPos;

        pdat.Type = Points[n].Type;
#if NSOFTCLASSES > 1
        pdat.SofteningClass = Points[n].SofteningClass;
#endif
        pdat.aold = Points[n].OldAcc;
#if defined(PMGRID) && defined(PLACEHIGHRESREGION)
        pdat.InsideOutsideFlag = Points[n].InsideOutsideFlag;
#endif

        int idx  = ResultIndexList[n];
        pdat.acc = &ResultsActiveImported[idx].GravAccel;
#ifdef EVALPOTENTIAL
        pdat.pot = &ResultsActiveImported[idx].Potential;
#endif
        pdat.GravCost = &ResultsActiveImported[idx].GravCost;

        pdat.bullet = idx;
        pdat.idx_pre = n;
        pdat.bulletVel = Points[n].Vel;
        pdat.mass = Points[n].Mass;
        pdat.numngb = 0;
        pdat.timeBinGrav = Points[n].TimeBinGrav;
        pdat.foreignTask = Points[n].foreignTask;
        if (Points[n].Type != 1) {
            Terminate("SIDM: Points[n].Type != 1");
        }
        if (All.ForceSoftening[Points[n].SofteningLengthClass] <= 0) {
            Terminate("--- SIDM: All.ForceSoftening[Points[n].SofteningLengthClass] <= 0, ForceSoftLen=%g, SoftType=%d",
                      All.ForceSoftening[Points[n].SofteningLengthClass], Points[n].SofteningLengthClass);
        }
        if (useAdpSmLSIDM) {
            Terminate("SIDM: unexpected here for getting sml");
        } else {
            pdat.typicalDist = All.ForceSoftening[Points[n].SofteningLengthClass];
        }
      }

#if NSOFTCLASSES > 1
      if (useAdpFSLGrav) {
          MyReal initFSL = All.ForceSoftening[pdat.SofteningClass];
          if (i > Tp->NumPart) Terminate("SIDM-CHECK: should not have imported treepoint particles under this setup");
          if (Tp->P[i].initHsml) {
              pdat.h_i = All.CurrFSLByCouN;
              pdat.h_i = std::min(pdat.h_i, initFSL);
              pdat.h_i = std::max(pdat.h_i, Tp->P[i].minHsml);
              totAdpFSLGrav += pdat.h_i;
              totNumAdpFSLGrav++;
          } else {
              pdat.h_i = All.ForceSoftening[pdat.SofteningClass];
          }
      } else {
          pdat.h_i = All.ForceSoftening[pdat.SofteningClass];
      }
      totFSLGrav += pdat.h_i;
      totNumFSLGrav++;
#else
      pdat.h_i = All.ForceSoftening[0];
#endif

    return ptype;
  }

  struct bulletScatterData {
      int bullet;
      MyFloat bulletVel[3];
      MyIntPosType bulletPos[3];
      MyDouble bulletMass;          // particle mass
      int idx_pre;                  // only use for index(active + non active) in treepoint particles
      int parType;                  // particle type, e.g. NODE_TYPE_LOCAL_PARTICLE, NODE_TYPE_TREEPOINT_PARTICLE ...
      int foreignTask;
      double probConstraint;
      bool probGrt1;
  };

  struct partnerScatterData {
      MyIntPosType partnerPos[3];
      MyFloat partnerVel[3];
      int p_type;      // particle type: NODE_TYPE_FETCHED_PARTICLE or NODE_TYPE_LOCAL_PARTICLE
      int foreigntask;
      int shmrank;    // corresponding local shared memory rank
      int handle;
      int p;          // this particle's position
      int ghost_rank;         /* ghost rank for fetched particle */
  };

  /* use for Vogelsberger's algorithom */
  struct scatter_part_data {
      MyIDType particleID;
      bool isScattered;
      bool hasPartner;
      MyIDType partnerID;
      int p_type;       /* particle type */
      bool setBulletData;
      bulletScatterData bulletScaData;
      bool setPartnerData;
      partnerScatterData partnerScaData;
  };

  /* use for modified overlap algo. */
  struct scPltOverlapData {
      bool isBullet;
      int bullet;
      int shmrank;    /* corresponding local shared memory rank */
      int p;          /* this particle's position */
  };

    struct ngbdata_sidm_grav {
        MyIntPosType IntPos[3];
        MyFloat Vel[3];
        MyDouble Mass;
        unsigned char Type;
        signed char TimeBinGrav;

        int p_type;      /* particle type: NODE_TYPE_FETCHED_PARTICLE or NODE_TYPE_LOCAL_PARTICLE */
        int foreigntask;
        int shmrank;    /* corresponding local shared memory rank */
        int handle;
        int p;          /* this particle's position */
        MyIDType partnerID;
        int ghost_rank;         /* ghost rank for fetched particle */

        // Constructor for LOCAL_PARTICLE, TREEPOINT_PARTICLE and FETCHED_PARTICLE
        ngbdata_sidm_grav(const MyIntPosType ip[3], const MyFloat v[3], MyDouble m,
                          unsigned char t, signed char tb, int p_t, int f_task,
                          int s_rank, int hdl, int pp, MyIDType ngbID, int gt_rank)
                : Mass(m), Type(t), TimeBinGrav(tb), p_type(p_t), foreigntask(f_task), shmrank(s_rank), handle(hdl),
                p(pp), partnerID(ngbID), ghost_rank(gt_rank)
        {
            for (int i = 0; i < 3; ++i) {
                IntPos[i] = ip[i];
                Vel[i] = v[i];
            }
        }
    };

    ngbdata_sidm_grav *Ngb_sidm_dat_grav;

    struct Candidate {
        double dr;                         // computed distance
        ngbdata_sidm_grav *data;           // pointer to the candidate neighbor
    };

    // Comparator for the max-heap: the candidate with the largest dr will be on top.
    struct CandidateComparator {
        bool operator()(const Candidate &a, const Candidate &b) const {
            return a.dr < b.dr;
        }
    };

    // Comparator for sorting candidates in increasing order of distance.
    static bool compareCandidates(const Candidate &a, const Candidate &b) {
        return a.dr < b.dr;
    }

    struct ngbdata_density_sidm
    {
        MyIntPosType *IntPos;
        MyDouble Mass;
    };

    ngbdata_density_sidm *Ngbdensdat;

    struct kernel_density
    {
        double dpos[NUMDIMS];
        double r;
        double dv[NUMDIMS];
        double wk, dwk;
        double hinv, hinv3, hinv4;
        double mj_wk;
    };

    struct posCenFSLSIDM {
        double posForFSL[3];   // particle position at its current time
        double r2;             // squared distance from centre
        double potentialFSL;   // potential
    };

    MPI_Datatype create_MPI_posCen_type() {
        MPI_Datatype dtype;
        int blocklen[3] = {3, 1, 1};
        MPI_Aint disp[3];
        disp[0] = static_cast<MPI_Aint>(offsetof(posCenFSLSIDM, posForFSL));
        disp[1] = static_cast<MPI_Aint>(offsetof(posCenFSLSIDM, r2));
        disp[2] = static_cast<MPI_Aint>(offsetof(posCenFSLSIDM, potentialFSL));
        MPI_Datatype types[3] = {MPI_DOUBLE, MPI_DOUBLE, MPI_DOUBLE};
        MPI_Type_create_struct(3, blocklen, disp, types, &dtype);
        MPI_Type_commit(&dtype);
        return dtype;
    }

    enum Command : int {
        CMD_TRY_SCAT = 0,
        CMD_INSERT_MULTI_SC_PTL = 1,
        CMD_DONE_P2 = 2,
        CMD_TRY_SC_OVERLAP = 3,
    };

    /*  { int , unsigned int , unsigned int }  */
    struct Msg {
        int cmd;
        MyIDType a, b;
    };

    struct BulletInfoInldMsg {
        Msg btMsg;
        MyIDType particleIDForSc;

        BulletInfoInldMsg(int cmd, MyIDType a, MyIDType b)
                : particleIDForSc(a) {
            if (a > b) std::swap(a, b);
            btMsg = {cmd, a, b};
        }
    };

    inline MPI_Datatype makeMsgType() {
        MPI_Datatype t;
        int blen[3] = {1, 1, 1};
        MPI_Aint disp[3];
        Msg dummy;
        MPI_Aint base;
        MPI_Get_address(&dummy, &base);
        MPI_Get_address(&dummy.cmd, &disp[0]);
        MPI_Get_address(&dummy.a, &disp[1]);
        MPI_Get_address(&dummy.b, &disp[2]);
        for (int i = 0; i < 3; ++i) disp[i] -= base;
        // should convert if MyIDType is not IDS_32BIT
        MPI_Datatype types[3] = {MPI_INT, MPI_UNSIGNED, MPI_UNSIGNED};
        MPI_Type_create_struct(3, blen, disp, types, &t);
        MPI_Type_commit(&t);
        return t;
    }

    static int insertSym(std::unordered_map<MyIDType, std::unordered_set<MyIDType>> &table, MyIDType a, MyIDType b) {

        if (a > b) std::swap(a, b);

        auto& setA  = table[a];
        if (setA.find(b) != setA.end()) {
            // this event is repeated scattering
            return 0;
        }

        auto& setB  = table[b];
        bool multi = (setA.size() > 0) || (setB.size() > 0);
        if (multi) {
            // this event is multi-scattering
            return 1;
        } else {
            // this event is first scattering for a and b
            setA.insert(b);
            setB.insert(a);
            return 2;
        }
    }

    static int insertSymOverlap(
            std::unordered_map<MyIDType, std::unordered_set<MyIDType>> &table, MyIDType a, MyIDType b) {

        if (a > b) std::swap(a, b);

        auto& setA  = table[a];
        if (setA.find(b) != setA.end()) {
            // this event is repeated scattering
            return 0;
        }

        setA.insert(b);
        table[b].insert(a);
        return 1;
    }

    static void insertMultiScSym(
            std::unordered_map<MyIDType, std::unordered_set<MyIDType>> &table, MyIDType a, MyIDType b) {
        table[a].insert(b);
        table[b].insert(a);
    }

    static inline void pushForSc(std::vector<BulletInfoInldMsg> &v, int cmd, MyIDType a, MyIDType b) {
        v.emplace_back(cmd, a, b);
    }

    static inline std::uint64_t packIdsOverlapSc(MyIDType a, MyIDType b) {
        if (a > b) std::swap(a, b);
        return (static_cast<std::uint64_t>(a) << 32) | b;
    }

    static inline void kernel_hinv(double h, double *hinv, double *hinv3, double *hinv4)
    {
        *hinv = 1.0 / h;

        *hinv3 = *hinv * *hinv * *hinv;

        *hinv4 = *hinv3 * *hinv;
    }

    static inline void kernel_main(double u, double hinv3, double hinv4, double *wk, double *dwk, int mode) {
        // use cubic spline kernel
        double NORM = (8.0 / M_PI);
        if (u < 0.5) {
            if (mode >= COMPUTE_WK_AND_DWK)
                *dwk = u * (18.0 * u - 12.0);
            if (mode <= COMPUTE_WK_AND_DWK)
                *wk = (1.0 + 6.0 * (u - 1.0) * u * u);
        } else {
            double t1 = (1.0 - u);
            double t2 = t1 * t1;
            if (mode >= COMPUTE_WK_AND_DWK)
                *dwk = -6.0 * t2;
            if (mode <= COMPUTE_WK_AND_DWK)
                *wk = 2.0 * t2 * t1;
        }
        if (mode >= COMPUTE_WK_AND_DWK)
            *dwk *= NORM * hinv4;
        if (mode <= COMPUTE_WK_AND_DWK)
            *wk *= NORM * hinv3;
    }

  inline void gwalk_open_node(const pinfo &pdat, int i, char ptype, gravnode *nop, int mintopleafnode, int committed,
                              int &expcount);
    inline void pre_gwalk_open_node(
            const pinfo &pdat, int i, char ptype, gravnode *nop, int mintopleafnode, int committed, int &expcount);

    inline void sidm_gwalk_open_node(pinfo &pdat, int i, char ptype, gravnode *nop, int mintopleafnode, int committed,
                                     std::vector<ngbdata_sidm_grav> &vecNgbSIDM,
                                     std::unordered_map<MyIDType, std::vector<ngbdata_sidm_grav>> &bulletWithFetchedNgbsMap);

    inline void sidm_gwalk_open_node2(
            gravnode *nop, int mintopleafnode, int committed, std::vector<int> &cands, int &npnz, int &totngbn,
            int &totscat, std::vector<export_vel_nonactive_treepoint_grav> &vecResTreePGra,
            std::vector<export_vel_sidm_grav> &vecResExpFetchGrav);
  void gravity_force_interact(const pinfo &pdat, int i, int no, char ptype, char no_type, unsigned char shmrank, int mintopleafnode,
                              int committed, int &expcount);
    void grav_treewalk_sidm_interact(const pinfo &pdat, int i, int no, char ptype, char no_type, unsigned char shmrank, int mintopleafnode,
                                int committed, int &expcount);
  void sidm_walk_grav(pinfo &pdat, int i, int no, char ptype, char no_type, unsigned char shmrank, int mintopleafnode,
                      int committed, std::vector<ngbdata_sidm_grav> &vecNgbSIDM,
                      std::unordered_map<MyIDType, std::vector<ngbdata_sidm_grav>> &bulletWithFetchedNgbsMap);

    void sidm_walk_grav2(int no, char no_type, unsigned char shmrank, int mintopleafnode, int committed,
                         std::vector<int> &cands, int &npnz, int &totngbn, int &totscat,
                         std::vector<export_vel_nonactive_treepoint_grav> &vecResTreePGra,
                         std::vector<export_vel_sidm_grav> &vecResExpFetchGrav);

    void sidm_grav_scatter_kernel(pinfo &pdat, int &totscat,
                                  std::vector<export_vel_nonactive_treepoint_grav> &vecResTreePGra,
                                  std::vector<export_vel_sidm_grav> &vecResExpFetchGrav,
                                  std::vector<ngbdata_sidm_grav> &vecNgbSIDM, long long &totProbGrt1,
                                  double DesNumNgbSIDM, double fixed_sigma_m, bool useTimeDependentCrossSection);

    void sidm_mod_overlap_alg(pinfo &pdat, std::vector<ngbdata_sidm_grav> &vecNgbSIDM, double DesNumNgbSIDM,
                              double fixed_sigma_m, bool useTimeDependentCrossSection, int &totscat,
                              long long &totProbGrt1, MPI_Datatype MSG);

    void sidm_mod_overlap_alg_stats(pinfo &pdat, std::vector<ngbdata_sidm_grav> &vecNgbSIDM, double DesNumNgbSIDM,
                                    double fixed_sigma_m, bool useTimeDependentCrossSection,
                                    std::unordered_map<MyIDType, std::unordered_set<MyIDType>> &scPrOverlapMemo,
                                    std::unordered_map<MyIDType, scPltOverlapData> &idPtlScOverlapMap,
                                    std::unordered_set<std::uint64_t> &idPtlPairOverlapMap,
                                    bool getTopExpeNByDisOverlap);

    void sidmModOverlapAlgCalSc(std::unordered_map<MyIDType, std::unordered_set<MyIDType>> &scPrOverlapMemo,
                                std::unordered_map<MyIDType, scPltOverlapData> &idPtlScOverlapMap, int &totscat,
                                long long &totProbGrt1, double fixed_sigma_m, bool useTimeDependentCrossSection);

    void doScModOverlapSIDM(std::unordered_map<MyIDType, std::unordered_set<MyIDType>> &scPrOverlapMemo,
                            std::unordered_map<MyIDType, scPltOverlapData> &idPtlScOverlapMap, int &totscat,
                            std::vector<Msg> &reqBatch, std::vector<int> &repBatch);

    void sidm_scat_vogelsberger(pinfo &pdat, int &totscat,
                                  std::vector<export_vel_nonactive_treepoint_grav> &vecResTreePGra,
                                  std::vector<export_vel_sidm_grav> &vecResExpFetchGrav,
                                  std::vector<ngbdata_sidm_grav> &vecNgbSIDM);

    void sidm_scat_modified_vogels(pinfo &pdat, std::vector<ngbdata_sidm_grav> &vecNgbSIDM,
                                   std::unordered_map<MyIDType, scatter_part_data> &scatterMemo,
                                   bool useProbConstraint, double MaxProbConstraint, double DesNumNgbSIDM,
                                   double fixed_sigma_m, bool useTimeDependentCrossSection, double sigma_m0,
                                   double w_cs, bool useRutherfordSCTIDependCroSec);

    void calScatterVogelsAlg(int &totscat, std::unordered_map<MyIDType, scatter_part_data> &scatterMemo,
                             std::unordered_set<MyIDType> &nonActivePScaMemo, double &totSml, double &totProbConstraint,
                             double &totDiffEgy, double &totDiffMtm, long long &totProbGrt1, bool allowMultiScatter,
                             double tolerateMultiScFac, std::vector<export_vel_sidm_grav> &vecResExpFetchGrav);

    void initScatterMemo(std::unordered_map<MyIDType, scatter_part_data> &scatterMemo, bool useActivePtl);

    void sidm_grav_scatter_kernel2(pinfo &pdat, int &totscat,
                                   std::vector<export_vel_nonactive_treepoint_grav> &vecResTreePGra,
                                   std::vector<export_vel_sidm_grav> &vecResExpFetchGrav,
                                   std::vector<ngbdata_sidm_grav> &vecNgbSIDM);

  inline int evaluate_particle_node_opening_criterion_and_interaction(const pinfo &pdat, gravnode *nop);
  inline int sidm_grav_eval_node_opening_criterion(pinfo &pdat, gravnode *nop);

    inline int sidm_grav_eval_node_opening_criterion2(gravnode *nop, std::vector<int> &cands, std::vector<int> &ncds);
  inline int sidm_pre_grav_node_opening_criterion(const pinfo &pdat, gravnode *nop);

  inline void evaluate_particle_particle_interaction(const pinfo &pdat, const int no, const char jtype, int no_task,
                                                     int &expcount);
    inline void eval_pre_pp_interaction(const pinfo &pdat, const int no, const char jtype, int no_task, int &expcount);

    inline void sidm_grav_eval_pp_interaction(pinfo &pdat, const int no, const char jtype, int no_task,
                                              std::vector<ngbdata_sidm_grav> &vecNgbSIDM,
                                              std::unordered_map<MyIDType, std::vector<ngbdata_sidm_grav>>
                                              &bulletWithFetchedNgbsMap);

    inline void addBulletIDWithFetchedOrSpaceLmt(pinfo &pdat, std::vector<ngbdata_sidm_grav> &vecNgbSIDM,
                                                 std::unordered_map<MyIDType, std::vector<ngbdata_sidm_grav>>
                                                 &bulletWithFetchedNgbsMap);

    inline void sidm_grav_eval_pp_interaction2(
            const int no, const char jtype, int shmrank, std::vector<int> &cands, int &npnz, int &totngbn, int &totscat,
            std::vector<export_vel_nonactive_treepoint_grav> &vecResTreePGra,
            std::vector<export_vel_sidm_grav> &vecResExpFetchGrav);

    double get_Wij(double h, double dr);

    double sigmaViscosityCroSec(double vr, double sigma_m0 = 147.1, double w_cs = 120.0);

    double sigmaTiDepdentCroSec(double vr, double sigma_m0, double w_cs, bool useRutherfordSCTIDependCroSec);

    double sigmaViscosityCroSecRutherford(double vr, double sigma_m0, double w_cs);

    double sigmaViscosityCroSecMoller(double vr, double sigma_m0, double w_cs);

    void calDensitiySIDM(int ntarget, int *targetlist, int &max_ncycles);

    inline void clear_density_res_sidm(particle_data *P);

    inline void sidm_density_interact(pinfo &pdat, int no, char no_type, unsigned char shmrank, int mintopleafnode, int committed);

    inline int sidm_density_evaluate_particle_node_opening_criterion(pinfo &pdat, gravnode *nop);

    inline void sidm_density_open_node(pinfo &pdat, gravnode *nop, int mintopleafnode, int committed);

    inline void sidm_density_check_particle_particle_interaction(pinfo &pdat, int p, int p_type, unsigned char shmrank);

    void density_evaluate_kernel_sidm(pinfo &pdat);

    bool compute_halo_params(const std::vector<posCenFSLSIDM>& global, double rho_crit, double& R200, double& rs,
                             double& c200, double mass, int nbins);

    void ownerLoop(int nRanks, MPI_Datatype MSG);

    void doMultiScatterByVogel(scatter_part_data &bullet, int &totscat, double &totSml, double &totProbConstraint,
                               double &totDiffEgy, double &totDiffMtm, long long &totProbGrt1,
                               std::vector<export_vel_sidm_grav> &vecResExpFetchGrav);

    template <typename T>
    inline double sq_norm3(const T (&v)[3])
    {
        return v[0]*v[0] + v[1]*v[1] + v[2]*v[2];
    }

    template <typename T1, typename T2>
    inline double dot3(const T1 (&a)[3], const T2 (&b)[3])
    {
        return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
    }

    template <typename Tsrc, typename Tdst>
    inline void copy3(const Tsrc (&src)[3], Tdst (&dst)[3])
    {
        std::copy_n(src, 3, dst);
    }
};

#endif
