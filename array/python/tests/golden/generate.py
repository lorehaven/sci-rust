#!/usr/bin/env python3
"""Writes list_cases.tsv: what CPython does in each case that tests/test_suite/python_parity.rs runs through PythonArray.

    python3 tests/golden/generate.py        # from array/python; rewrites tests/golden/list_cases.tsv

Each case is a name and a few statements that leave their result in `r`; the file holds `repr(r)`, or the name of the
exception the statements raised. The same case, by name, is written out in Rust in python_parity.rs, and the test fails if
the two do not agree. Regenerate with the Python you want to match (the file says which one it was).
"""
import functools
import os
import sys

CASES = [
    # --- methods
    ("append", "a=[1,2,3,4]; a.append(5); r=a"),
    ("extend", "a=[1,2]; a.extend([3,4]); r=a"),
    ("extend_empty", "a=[1,2]; a.extend([]); r=a"),
    ("insert_middle", "a=[1,2,3,4]; a.insert(2,9); r=a"),
    ("insert_front", "a=[1,2,3,4]; a.insert(0,9); r=a"),
    ("insert_past_end", "a=[1,2,3,4]; a.insert(10,9); r=a"),
    ("insert_negative", "a=[1,2,3,4]; a.insert(-1,9); r=a"),
    ("insert_far_negative", "a=[1,2,3,4]; a.insert(-10,9); r=a"),
    ("remove_first_equal", "a=[1,2,3,2]; a.remove(2); r=a"),
    ("remove_absent", "a=[1,2,3]; a.remove(9); r=a"),
    ("pop_last", "a=[1,2,3]; r=(a.pop(), a)"),
    ("pop_empty", "r=[].pop()"),
    ("pop_at", "a=[1,2,3]; r=(a.pop(1), a)"),
    ("pop_at_negative", "a=[1,2,3]; r=(a.pop(-1), a)"),
    ("pop_at_first_negative", "a=[1,2,3]; r=(a.pop(-3), a)"),
    ("pop_at_out_of_range", "a=[1,2,3]; r=a.pop(9)"),
    ("pop_at_empty", "r=[].pop(0)"),
    ("clear", "a=[1,2,3]; a.clear(); r=a"),
    ("index_found", "r=[10,2,30].index(2)"),
    ("index_absent", "r=[10,2,30].index(9)"),
    ("index_start", "r=[1,2,3,2,1].index(2,2)"),
    ("index_start_misses", "r=[1,2,3].index(1,1)"),
    ("index_negative_start", "r=[1,2,3,2].index(2,-2)"),
    ("index_start_stop", "r=[1,2,3,2,1].index(1,1,4)"),
    ("index_stop_misses", "r=[1,2,3,2,1].index(3,0,2)"),
    ("count", "r=[1,2,2,3,3,3].count(3)"),
    ("count_none", "r=[1,2].count(5)"),
    ("reverse", "a=[1,2,3]; a.reverse(); r=a"),
    ("copy", "a=[1,2]; b=a.copy(); b.append(3); r=(a,b)"),
    ("contains_true", "r=2 in [1,2,3]"),
    ("contains_false", "r=5 in [1,2,3]"),
    # --- indexes
    ("get_first", "r=[1,2,3,4][0]"),
    ("get_negative", "r=[1,2,3,4][-1]"),
    ("get_out_of_range", "r=[1,2,3,4][4]"),
    ("get_far_negative", "r=[1,2,3][-4]"),
    ("get_empty", "r=[][0]"),
    ("set_index", "a=[1,2,3]; a[0]=9; r=a"),
    ("set_negative", "a=[1,2,3]; a[-1]=9; r=a"),
    ("set_out_of_range", "a=[1,2,3]; a[5]=0; r=a"),
    ("del_index", "a=[1,2,3]; del a[1]; r=a"),
    ("del_negative", "a=[1,2,3]; del a[-1]; r=a"),
    ("del_out_of_range", "a=[1,2,3]; del a[10]; r=a"),
    # --- operators
    ("add", "r=[1,2]+[3]"),
    ("add_empty", "r=[]+[]"),
    ("mul", "r=[1,2]*2"),
    ("mul_zero", "r=[1,2]*0"),
    ("mul_negative", "r=[1,2]*-1"),
    ("rmul", "r=3*[1,2]"),
    ("iadd", "a=[1]; a+=[2,3]; r=a"),
    ("imul", "a=[1,2]; a*=2; r=a"),
    ("imul_zero", "a=[1,2]; a*=0; r=a"),
    ("eq_true", "r=[1,2]==[1,2]"),
    ("eq_false", "r=[1,2]==[1,3]"),
    ("eq_length", "r=[1,2]==[1,2,3]"),
    ("lt_element", "r=[1,2]<[1,3]"),
    ("lt_prefix", "r=[1,2]<[1,2,0]"),
    ("lt_empty", "r=[]<[0]"),
    ("ge_first_element", "r=[2]>=[1,9]"),
    ("lt_nested", "r=[[1],[2]]<[[1],[3]]"),
    # --- sorting
    ("sort", "a=[3,1,2,1]; a.sort(); r=a"),
    ("sort_reverse", "a=[3,1,2,1]; a.sort(reverse=True); r=a"),
    ("sort_floats", "a=[2.5,1.5,-3.0,0.0]; a.sort(); r=a"),
    ("sort_strings", "a=['b','a','c','ab']; a.sort(); r=a"),
    ("sort_key", "a=[11,12,3,13,2]; a.sort(key=lambda x: x//10); r=a"),
    ("sort_key_reverse_is_stable", "a=[11,12,3,13,2]; a.sort(key=lambda x: x//10, reverse=True); r=a"),
    ("sort_empty", "a=[]; a.sort(); r=a"),
    ("sorted_leaves_original", "a=[3,1,2]; b=sorted(a); r=(a,b)"),
    ("sorted_reverse", "r=sorted([3,1,2], reverse=True)"),
    ("sorted_key", "r=sorted([-3,1,-2], key=abs)"),
    # --- slices
    ("slice_basic", "r=[1,2,3,4,5][1:3]"),
    ("slice_open_end", "r=[1,2,3,4,5][2:]"),
    ("slice_open_start", "r=[1,2,3,4,5][:2]"),
    ("slice_all", "r=[1,2,3][:]"),
    ("slice_negative", "r=[1,2,3,4,5][-3:-1]"),
    ("slice_last_two", "r=[1,2,3,4,5][-2:]"),
    ("slice_step", "r=[1,2,3,4,5][::2]"),
    ("slice_step_from", "r=[1,2,3,4,5][1::2]"),
    ("slice_reverse", "r=[1,2,3,4,5][::-1]"),
    ("slice_negative_step_bounds", "r=[1,2,3,4,5][3:0:-1]"),
    ("slice_negative_step_negative_bounds", "r=[1,2,3,4,5][-1:-4:-2]"),
    ("slice_negative_step_open_stop", "r=[1,2,3,4,5][3::-1]"),
    ("slice_past_end", "r=[1,2,3][2:100]"),
    ("slice_before_start", "r=[1,2,3][-100:2]"),
    ("slice_empty_when_stop_before_start", "r=[1,2,3,4][3:1]"),
    ("slice_of_empty", "r=[][::-1]"),
    ("slice_zero_step", "r=[1,2,3][::0]"),
    ("slice_assign_replace", "a=[1,2,3,4]; a[1:3]=[7,8,9]; r=a"),
    ("slice_assign_shrink", "a=[1,2,3,4]; a[1:3]=[]; r=a"),
    ("slice_assign_insert", "a=[1,2,3,4]; a[2:2]=[7,8]; r=a"),
    ("slice_assign_whole", "a=[1,2,3]; a[:]=[9]; r=a"),
    ("slice_assign_past_end", "a=[1,2,3]; a[10:]=[9]; r=a"),
    ("slice_assign_stop_before_start", "a=[1,2,3,4]; a[3:1]=[9]; r=a"),
    ("slice_assign_extended", "a=[1,2,3,4]; a[::2]=[10,20]; r=a"),
    ("slice_assign_extended_mismatch", "a=[1,2,3,4]; a[::2]=[1]; r=a"),
    ("slice_assign_reverse", "a=[1,2,3,4]; a[::-1]=[10,20,30,40]; r=a"),
    ("slice_assign_zero_step", "a=[1,2,3]; a[::0]=[1]; r=a"),
    ("slice_del", "a=[1,2,3,4,5]; del a[1:3]; r=a"),
    ("slice_del_step", "a=[1,2,3,4,5]; del a[::2]; r=a"),
    ("slice_del_negative_step", "a=[1,2,3,4,5]; del a[::-2]; r=a"),
    ("slice_del_all", "a=[1,2,3]; del a[:]; r=a"),
    ("slice_del_empty_range", "a=[1,2,3]; del a[2:1]; r=a"),
    ("slice_del_zero_step", "a=[1,2,3]; del a[::0]; r=a"),
    # --- built-ins
    ("len", "r=len([1,2,3])"),
    ("min", "r=min([3,1,2])"),
    ("min_empty", "r=min([])"),
    ("max", "r=max([3,1,2])"),
    ("max_empty", "r=max([])"),
    ("min_first_of_equals", "r=min([(1,'a'),(1,'b')])"),
    ("sum_int", "r=sum([1,2,3])"),
    ("sum_float", "r=sum([0.5,0.25])"),
    ("sum_empty", "r=sum([])"),
    ("any_true", "r=any([0,0,1])"),
    ("any_empty", "r=any([])"),
    ("all_true", "r=all([1,2])"),
    ("all_false", "r=all([1,0])"),
    ("all_empty", "r=all([])"),
    ("zip", "r=list(zip([1,2,3],['a','b']))"),
    ("enumerate", "r=list(enumerate(['a','b'], 1))"),
    ("reversed", "r=list(reversed([1,2,3]))"),
    ("map", "r=list(map(lambda x: x*2, [1,2,3]))"),
    ("filter", "r=list(filter(lambda x: x%2==0, [1,2,3,4]))"),
    ("reduce", "r=functools.reduce(lambda x,y: x*y, [1,2,3,4], 1)"),
    ("range", "r=list(range(5))"),
    ("range_start_stop", "r=list(range(2,6))"),
    ("range_step", "r=list(range(2,10,3))"),
    ("range_negative_step", "r=list(range(5,0,-2))"),
    ("range_empty", "r=list(range(5,0))"),
    ("range_zero_step", "r=list(range(0,5,0))"),
    # --- repr
    ("repr_empty", "r=[]"),
    ("repr_ints", "r=[1,-2,300]"),
    ("repr_floats", "r=[1.0,2.5,1e16,1e15,1e-5,0.0001,0.1+0.2,-0.0,1e22,123456789012345680.0,1.5e-7,float('inf'),float('-inf'),float('nan'),0.0010004043579101562,5e-324,1.7976931348623157e308,2.0**-1074*3]"),
    ("repr_strings", "r=['a',\"it's\",'say \"hi\"','both \\' and \"','a\\nb\\t\\\\','']"),
    ("repr_bools", "r=[True,False]"),
    ("repr_nested", "r=[[1,2],[],[3]]"),
    ("repr_tuples_and_none", "r=[(1,),(1,'a'),(1,2,3),None]"),
    ("truthy_empty", "r=bool([])"),
    ("truthy_nonempty", "r=bool([0])"),
]


def run(code):
    env = {"functools": functools}
    try:
        exec(code, env)
        return repr(env["r"])
    except Exception as e:  # noqa: BLE001 - the exception's name is the result
        return type(e).__name__


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "list_cases.tsv")
    names = [n for n, _ in CASES]
    assert len(names) == len(set(names)), "duplicate case names"
    with open(out, "w") as f:
        f.write(f"# generated by generate.py with Python {sys.version.split()[0]}; do not edit\n")
        for name, code in CASES:
            result = run(code)
            assert "\t" not in result and "\n" not in result, name
            f.write(f"{name}\t{result}\n")
    print(f"wrote {out}: {len(CASES)} cases")


if __name__ == "__main__":
    main()
