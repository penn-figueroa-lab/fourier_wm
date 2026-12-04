"""Interpret recorded timing schemas without changing scientific outcomes."""
import math


def planning_samples(result):
    timing=result.get('timing',{});planning=timing.get('plan_seconds',[])
    gains=timing.get('gain_seconds',[]);compilation=timing.get('compilation_seconds',[])
    schema=result.get('timing_schema','legacy_unspecified');values=[];gain_values=[];kept=[];excluded=0
    for i,value in enumerate(planning):
        if schema!='disjoint_solver_gain_v2' and gains:
            # Legacy plan time subtracts total compilation, while gain time
            # includes gain compilation. Their difference is exact only when
            # neither solver nor gain builder compiled during this call.
            if i>=len(compilation) or compilation[i]!=0:
                excluded+=1;continue
            if i>=len(gains):raise ValueError('Unpaired legacy solver/gain timings')
            value-=gains[i]
        if not math.isfinite(value) or value<0:
            raise ValueError('Invalid derived solver time; inspect original timing schema')
        values.append(value)
        kept.append(i)
        if gains:
            if i>=len(gains) or not math.isfinite(gains[i]) or gains[i]<0:
                raise ValueError('Invalid gain timing')
            gain_values.append(gains[i])
    horizons=result.get('replan_horizons',[])
    h25=[value for i,value in zip(kept,values) if i<len(horizons) and horizons[i]==25]
    return dict(values=values,gain_values=gain_values,horizon_25_values=h25,schema=schema,samples_used=len(values),
                excluded_legacy_compilation_calls=excluded,
                note='Legacy feedback compilation calls omitted from component timings; all task outcomes retained.' if excluded else None)
