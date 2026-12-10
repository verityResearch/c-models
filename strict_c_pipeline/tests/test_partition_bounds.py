"""Qualification probes for bounded partition-style array accesses."""
import pytest

from src.verification import forced_edge_state as state

pytestmark = pytest.mark.usefixtures("state_proof_enabled")


def bounds(code):
    proof = state.make_proof(state.parsed_functions(code))
    with state._RecursionLimit():
        value = proof.call("f", state.full_domain_arguments(proof, "f"))
    return value.low, value.high


def test_bounded_dual_scan_with_swap_proves():
    code = ("static size_t p(int *a,size_t k){"
            "size_t i=0,j=k-1;int pivot=a[0];"
            "while(i<k&&a[i]<pivot)++i;"
            "while(j<k&&a[j]>pivot){if(j==0)return 0;--j;}"
            "if(i<j){int t=a[i];a[i]=a[j];a[j]=t;}return i;}"
            "int f(int x){int *a=malloc(4*sizeof(int));if(a==0)return -1;"
            "a[0]=1;a[1]=2;a[2]=3;a[3]=4;size_t r=p(a,4);free(a);"
            "return (int)r;}")
    assert bounds(code) == (-1, 0)


def test_partition_with_unbounded_pivot_preserves_bounds_refusal():
    code = ("static size_t p(int *a,size_t k){"
            "size_t i=0,j=k-1;int pivot=a[0];"
            "for(;;){while(a[i]<pivot)++i;while(a[j]>pivot)--j;"
            "if(i>=j)return j;{int t=a[i];a[i]=a[j];a[j]=t;}++i;--j;}}"
            "int f(int seed){int *a=malloc(4*sizeof(int));if(a==0)return -1;"
            "a[0]=seed;a[1]=1;a[2]=2;a[3]=3;size_t r=p(a,4);free(a);"
            "return (int)r;}")
    with pytest.raises(state.Unsupported, match="array index not proven in bounds"):
        bounds(code)
