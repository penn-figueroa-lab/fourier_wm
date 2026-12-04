"""Model-blind, versioned object-motion tasks over whole-episode holdouts."""
import xml.etree.ElementTree as ET
import numpy as np

PROTOCOL='robotics_object_motion_goal25_v1'


def validate_motion_tasks(document, manifest):
    """Reject relabelled, shortened, duplicated or weakened task definitions."""
    required=dict(protocol_variant=PROTOCOL,dataset_identity=manifest['identity'],
        split=manifest['split'],goal_offset=25,budget_commands=25,
        minimum_start_commands=25,candidate_stride_commands=5,
        minimum_reference_object_displacement_m=.08,position_tolerance_m=.04,
        workspace_xyz_m=[[-.6,-.6,.79],[.6,.6,1.5]])
    if manifest['split'] not in ('validation','test') or any(document.get(k)!=v for k,v in required.items()):
        raise ValueError('Object-motion protocol or held-out dataset contract differs')
    seen=set()
    for task in document['tasks']:
        e,s,g=(task[k] for k in ('episode','start','goal_index'))
        if (any(not isinstance(v,int) or isinstance(v,bool) for v in (e,s,g))
            or not 0<=e<len(manifest['lengths']) or s<25 or s%5
            or g!=s+25 or g>=manifest['lengths'][e] or (e,s) in seen):
            raise ValueError('Invalid or duplicate object-motion window')
        if task.get('reset_seed')!=document['seed']:
            raise ValueError('Task reset seed differs from the shared list')
        seen.add((e,s))
    if not seen:raise ValueError('Object-motion tasks cannot be empty')
    if document.get('selected_unique_episodes')!=len({e for e,_ in seen}):
        raise ValueError('Declared independent episode count differs from the actual task list')


def validate_motion_source(task, positions):
    """Check eligibility against canonical recorded states, not JSON claims."""
    xyz=np.asarray(positions,dtype=float)
    if xyz.shape!=(26,3) or not np.isfinite(xyz).all():
        raise ValueError('Expected26 finite source object positions')
    if not ((xyz>=np.array([-.6,-.6,.79])).all() and (xyz<=np.array([.6,.6,1.5])).all()):
        raise ValueError('Source object-motion segment leaves declared workspace')
    distance=float(np.linalg.norm(xyz[-1]-xyz[0]))
    if distance<.08 or not np.isclose(distance,task['reference_object_displacement_m'],rtol=1e-7,atol=1e-9):
        raise ValueError('Source object motion differs from the frozen eligibility record')
    return distance


def free_joint_state_index(xml, name):
    """MuJoCo flattened state begins with time, then qpos in joint order."""
    world=ET.fromstring(xml).find('worldbody')
    if world is None:raise ValueError('Missing MJCF worldbody')
    offset=1;found=[]
    for node in world.iter():
        if node.tag not in ('joint','freejoint'):continue
        kind='free' if node.tag=='freejoint' else node.get('type','hinge')
        width=7 if kind=='free' else 4 if kind=='ball' else 1
        if node.get('name')==name:
            if width!=7:raise ValueError('Object must have a free joint')
            found.append(offset)
        offset+=width
    if len(found)!=1:raise ValueError('Expected one named free joint')
    return found[0]


def object_motion_tasks(manifest,positions,*,groups=None,count=50,seed=42):
    """Select by recorded physics only, before loading any model or zero result.

    Criteria are fixed here: 25-command horizon, start >=25, stride5, net
    object displacement >=8cm, and source trajectory inside declared workspace.
    Never select on expert replay success, learned outcomes or zero performance.
    """
    if manifest['split'] not in ('validation','test'):raise ValueError('Held-out episodes required')
    if len(positions)!=len(manifest['lengths']):raise ValueError('Episode count mismatch')
    if not isinstance(count,int) or isinstance(count,bool) or count<=0:raise ValueError('Positive integer task count required')
    groups=['all']*len(positions) if groups is None else groups
    if len(groups)!=len(positions):raise ValueError('Group count mismatch')
    lo=np.array([-.6,-.6,.79]);hi=np.array([.6,.6,1.5]);pool={};eligible=0
    for episode,(xyz,length,group) in enumerate(zip(positions,manifest['lengths'],groups)):
        xyz=np.asarray(xyz,dtype=float)
        if xyz.shape!=(length,3) or not np.isfinite(xyz).all():raise ValueError('Finite aligned xyz required')
        candidates=[]
        for start in range(25,length-25,5):
            goal=start+25;segment=xyz[start:goal+1]
            if not ((segment>=lo).all() and (segment<=hi).all()):continue
            displacement=float(np.linalg.norm(xyz[goal]-xyz[start]))
            if displacement<.08:continue
            candidates.append(dict(episode=episode,start=start,goal_index=goal,reset_seed=seed,
                reference_object_displacement_m=displacement,group=str(group)))
        if candidates:pool.setdefault(str(group),{})[episode]=candidates;eligible+=len(candidates)
    if eligible<count:raise ValueError(f'Only{eligible} eligible object-motion windows; need{count}; no padding or relaxed threshold')
    rng=np.random.default_rng(seed)
    for episodes in pool.values():
        for rows in episodes.values():rng.shuffle(rows)
    # Balance source groups, then episodes. Overlapping windows remain explicit.
    order={g:list(rng.permutation(sorted(v))) for g,v in sorted(pool.items())};cursor={g:0 for g in order}
    chosen=[]
    while len(chosen)<count:
        for group in order:
            ids=order[group]
            for _ in range(len(ids)):
                e=int(ids[cursor[group]%len(ids)]);cursor[group]+=1
                if pool[group][e]:chosen.append(pool[group][e].pop());break
            if len(chosen)==count:break
    return dict(protocol_variant=PROTOCOL,dataset_identity=manifest['identity'],split=manifest['split'],
        goal_offset=25,budget_commands=25,minimum_start_commands=25,candidate_stride_commands=5,
        minimum_reference_object_displacement_m=.08,position_tolerance_m=.04,workspace_xyz_m=[lo.tolist(),hi.tolist()],
        seed=seed,tasks=chosen,eligible_windows=eligible,eligible_episodes=sum(map(len,pool.values())),
        selected_unique_episodes=len({x['episode'] for x in chosen}),
        sampling='Balanced source groups then episodes; randomized windows without replacement; no model, zero-baseline, or expert-replay outcome filtering',
        uncertainty_unit='Episode clusters;50windows are not necessarily50independent demonstration episodes',
        scope='Project25-command object-motion goal reaching; not full insertion/bin-placement success')


def prepare_motion_tasks(manifest_path,output,*,count=50,seed=42,source_group=None):
    """Build an immutable task file directly from a verified prepared release."""
    import h5py
    from pathlib import Path
    from .data import read_manifest
    from .runtime import atomic_json,code_identity,file_hash
    manifest_path=Path(manifest_path).resolve();output=Path(output).resolve()
    receipt=output.with_suffix('.provenance.json')
    if output.exists() or receipt.exists():raise FileExistsError('Task files are immutable; choose a new output')
    manifest=read_manifest(manifest_path)
    task=manifest['environment']['kwargs']['task']
    joint='Can_joint0' if task=='PickPlaceCan' else 'SquareNut_joint0' if task.startswith('Square') else None
    if joint is None:raise ValueError('This object-motion protocol supports Square and Can only')
    positions=[];groups=[]
    decode=lambda value:value.decode() if isinstance(value,bytes) else str(value)
    with h5py.File(manifest['path']) as data:
        for offset,length in zip(data['ep_offset'][:],manifest['lengths']):
            offset=int(offset);address=free_joint_state_index(decode(data['model_xml'][offset]),joint)
            positions.append(np.asarray(data['state'][offset:offset+length,address:address+3]))
            groups.append(decode(data['distribution'][offset]) if 'distribution' in data else source_group or 'all')
    document=object_motion_tasks(manifest,positions,groups=groups,count=count,seed=seed)
    validate_motion_tasks(document,manifest)
    atomic_json(output,document)
    atomic_json(receipt,dict(manifest_sha256=file_hash(manifest_path),dataset_identity=manifest['identity'],
        prepared_hdf5_sha256=manifest['sha256'],source_sha256=code_identity(),task_file_sha256=file_hash(output),
        source_group_fallback=source_group,model_results_read=False))
    return document


def main(argv=None):
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--count',type=int,default=50)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--source-group',help='Declared release group when HDF5 has no distribution column')
    args=parser.parse_args(argv)
    prepare_motion_tasks(args.manifest,args.output,count=args.count,seed=args.seed,source_group=args.source_group)


if __name__=='__main__':main()
