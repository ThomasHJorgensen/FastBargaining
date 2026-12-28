// functions for calculating linear indices.
#ifndef MAIN
#define INDEX
#include "myheader.cpp"
#endif

namespace indexes {
    long long int index2(long long int i1,long long int i2,long long int N1,long long int N2){
        return i2 + i1*N2;
    }
    long long int index3(long long int i1,long long int i2,long long int i3,long long int N1,long long int N2, long long int N3){
        return i3 + i2*N3 + i1*N2*N3;
    }
    long long int index4(long long int i1,long long int i2,long long int i3,long long int i4,long long int N1,long long int N2, long long int N3, long long int N4){
        return i4 + (i3 + (i2 + i1*N2)*N3)*N4;
    }

    long long int index5(long long int i1,long long int i2,long long int i3,long long int i4,long long int i5,long long int N1,long long int N2, long long int N3, long long int N4, long long int N5){
        return i5 + (i4 + (i3 + (i2 + i1*N2)*N3)*N4)*N5;
    }

    long long int index6(long long int i1,long long int i2,long long int i3,long long int i4,long long int i5,long long int i6,long long int N1,long long int N2, long long int N3, long long int N4, long long int N5, long long int N6){
        return i6 + (i5 + (i4 + (i3 + (i2 + i1*N2)*N3)*N4)*N5)*N6;
    }
    long long int index7(long long int i1,long long int i2,long long int i3,long long int i4,long long int i5,long long int i6,long long int i7,long long int N1,long long int N2, long long int N3, long long int N4, long long int N5, long long int N6, long long int N7){
        return i7 + (i6 + (i5 + (i4 + (i3 + (i2 + i1*N2)*N3)*N4)*N5)*N6)*N7;
    }
    long long int index8(long long int i1,long long int i2,long long int i3,long long int i4,long long int i5,long long int i6,long long int i7,long long int i8,
        long long int N1,long long int N2, long long int N3, long long int N4, long long int N5, long long int N6, long long int N7, long long int N8){
        return i8 + (i7 + (i6 + (i5 + (i4 + (i3 + (i2 + i1*N2)*N3)*N4)*N5)*N6)*N7)*N8;
    }

    long long int index9(long long int i1,long long int i2,long long int i3,long long int i4,long long int i5,long long int i6,long long int i7,long long int i8, long long int i9,
        long long int N1,long long int N2, long long int N3, long long int N4, long long int N5, long long int N6, long long int N7, long long int N8, long long int N9){
        return i9 + (i8 + (i7 + (i6 + (i5 + (i4 + (i3 + (i2 + i1*N2)*N3)*N4)*N5)*N6)*N7)*N8)*N9;
    }

    long long int index10(long long int i1,long long int i2,long long int i3,long long int i4,long long int i5,long long int i6,long long int i7,long long int i8, long long int i9, long long int i10,
        long long int N1,long long int N2, long long int N3, long long int N4, long long int N5, long long int N6, long long int N7, long long int N8, long long int N9, long long int N10){
        return i10 + (i9 + (i8 + (i7 + (i6 + (i5 + (i4 + (i3 + (i2 + i1*N2)*N3)*N4)*N5)*N6)*N7)*N8)*N9)*N10;
    }

    long long int couple(long long int t, long long int type_w, long long int type_m, long long int iP, long long int iL, long long int iKw, long long int iKm, long long int iA, par_struct* par){
        return index8(t, type_w, type_m, iP, iL, iKw, iKm, iA, par->T, par->num_types, par->num_types, par->num_power, par->num_love, par->num_K, par->num_K, par->num_A);
    }
    long long int couple_d(long long int t, long long int type_w, long long int type_m, long long int ilw, long long int ilm, long long int iP, long long int iL, long long int iKw, long long int iKm, long long int iA, par_struct* par){
        return index10(t, type_w, type_m, ilw, ilm, iP, iL, iKw, iKm, iA, par->T, par->num_types, par->num_types, par->num_l, par->num_l, par->num_power, par->num_love, par->num_K, par->num_K, par->num_A);
    }
    long long int couple_pd(long long int t, long long int type_w, long long int type_m, long long int ilw, long long int ilm, long long int iP, long long int iL, long long int iKw, long long int iKm, long long int iA_pd, par_struct* par){
        return index10(t, type_w, type_m, ilw, ilm, iP, iL, iKw, iKm, iA_pd, par->T, par->num_types, par->num_types, par->num_l, par->num_l, par->num_power, par->num_love, par->num_K, par->num_K, par->num_A_pd);
    }

    // couple arrays that only store the period currently being solved (leading dimension of length 1, see setup_sol in DynamicTimeAllocationModel.py)
    long long int couple_d_now(long long int type_w, long long int type_m, long long int ilw, long long int ilm, long long int iP, long long int iL, long long int iKw, long long int iKm, long long int iA, par_struct* par){
        return index10(0, type_w, type_m, ilw, ilm, iP, iL, iKw, iKm, iA, 1, par->num_types, par->num_types, par->num_l, par->num_l, par->num_power, par->num_love, par->num_K, par->num_K, par->num_A);
    }
    long long int couple_pd_now(long long int type_w, long long int type_m, long long int ilw, long long int ilm, long long int iP, long long int iL, long long int iKw, long long int iKm, long long int iA_pd, par_struct* par){
        return index10(0, type_w, type_m, ilw, ilm, iP, iL, iKw, iKm, iA_pd, 1, par->num_types, par->num_types, par->num_l, par->num_l, par->num_power, par->num_love, par->num_K, par->num_K, par->num_A_pd);
    }

    long long int single(long long int t, long long int type, long long int iK, long long int iA, par_struct* par){
        return index4(t, type, iK, iA, par->T, par->num_types, par->num_K, par->num_A);
    }
    long long int single_d(long long int t, long long int type, long long int il, long long int iK, long long int iA, par_struct* par){
        return index5(t, type, il, iK, iA, par->T, par->num_types, par->num_l, par->num_K, par->num_A);
    }
    long long int single_pd(long long int t, long long int type, long long int il, long long int iK, long long int iA_pd, par_struct* par){
        return index5(t, type, il, iK, iA_pd, par->T, par->num_types, par->num_l, par->num_K, par->num_A_pd);
    }

    struct index_couple_struct {
        int t;
        int iL;
        int type_w;
        int type_m;
        int iKw;
        int iKm;
        int iA;
        par_struct *par; 
        long long int idx(long long int iP){
            return indexes::couple(t,type_w,type_m,iP,iL,iKw,iKm,iA,par); 
        }
    };

    typedef struct{
            // state levels
            int t;
            double love;
            double Kw;
            double Km;
            double A;
            double power;
            
            // indices
            int type_w;
            int type_m;
            int iL;
            int iKw;
            int iKm;
            int iA;

            // model content
            par_struct *par;
            sol_struct *sol;
    } state_couple_struct;

    typedef struct{
            // state levels
            int t;
            double K;
            double A;
            
            // indices
            int type;
            int iK;
            int iA;

            // model content
            par_struct *par;
            sol_struct *sol;
    } state_single_struct;
}