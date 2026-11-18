"""Generate a NEW notebook for exploratory selection/dose sensitivity.

This builder never executes a research cell. Replacing a differing notebook
requires explicit --rebuild-with-backup and preserves its exact prior bytes.
--self-test uses artificial data only, without reading study CSVs.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "plans/attention_selection_sensitivity_20261112"
NOTEBOOK = ROOT / "notebooks/25_selection_dose_sensitivity.ipynb"

SPEC = {
    "format_version": 1,
    "analysis_kind": "ADDITIONAL_EXPLORATORY_SELECTION_DOSE_V1",
    "analysis_status": "additional_exploratory_after_replication_results_known",
    "public_preregistration": False,
    "old_preregistration_changed": False,
    "cohorts": ["newhandpd", "uci395"],
    "architectures": ["gru", "mamba2"],
    "maskers": ["train_donor", "train_median"],
    "primary_analysis_unchanged": True,
    "original_bootstrap": {"n_boot": 5000, "seed": 2102},
    "sensitivity_bootstrap": {"n_boot": 5000, "seed": 2502},
    "confidence": 0.95,
    "min_ci_subjects": 10,
    "replay_atol": 1e-8,
    "replay_rtol": 1e-8,
    "normalization_floor": 1e-8,
    "dose_calipers": [0.025, 0.05, 0.10, 0.20, 0.50, 1.0],
    "original_dose_caliper": 0.05,
    "normalized_missing_mean_grid": [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0],
    "raw_D_missing_mean_grid": [-5.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 5.0],
    "scenario_grid_role": "Illustrative coordinates, not practical-benefit thresholds or plausible missing-effect limits",
    "diagnostic_features": ["duration_seconds", "n_patches", "confidence",
                            "normalized_entropy", "max_mass", "mean_requested_rms",
                            "max_relative_dose_gap", "mean_mask_jaccard", "label"],
    "dose_chunk_rows": 100000,
    "new_p_values": False,
    "new_CI_multiplicity_adjustment": "none; exploratory pointwise intervals",
    "propensity_model_or_IPW": "not fitted; no missing-at-random correction claimed",
    "training": False, "model_inference": False, "new_interventions": False,
}

HELPERS = r'''
import numpy as np
import pandas as pd

KEY = ['architecture','idx','target_seed','source_seed','masker']
IDENTITY = ['model_id','source_model_id','fold','record_id','subject','label']
BOOL_COLUMNS = ['primary_pair','own_complete','swap_complete','pair_eligible',
                'dose_matched_pair','normalization_eligible','stable_gate','class_agreement']

class AlignmentError(RuntimeError):
    pass

def require(condition, message):
    if not bool(condition):
        raise AlignmentError(message)

def as_bool(series):
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    values = series.astype(str).str.lower().map({'true':True,'false':False})
    require(values.notna().all(), 'Invalid or missing boolean: '+str(series.name))
    return values.astype(bool)

def hierarchy_weights(frame):
    """Weights sum to one within each subject; recalculate for declared support."""
    if frame.empty:
        return np.array([], dtype=float)
    return 1.0 / (
        frame.groupby('subject').idx.transform('nunique').to_numpy(float)
        * frame.groupby(['subject','idx']).target_seed.transform('nunique').to_numpy(float)
        * frame.groupby(['subject','idx','target_seed']).source_seed.transform('nunique').to_numpy(float)
    )

def subject_values(frame, column, subject_table):
    out = np.full(len(subject_table), np.nan)
    if frame.empty:
        return out
    valid = frame.loc[np.isfinite(frame[column])].copy()
    if valid.empty:
        return out
    values = pd.Series(valid[column].to_numpy(float)*hierarchy_weights(valid),
                       index=valid.subject.to_numpy()).groupby(level=0).sum()
    lookup = dict(zip(subject_table.subject, range(len(subject_table))))
    for subject, value in values.items():
        out[lookup[subject]] = float(value)
    return out

def bootstrap_counts(subject_table, n_boot, seed):
    require(subject_table.subject.is_unique, 'Duplicate subject-table row')
    rng = np.random.default_rng(seed)
    counts = np.zeros((n_boot,len(subject_table)), dtype=np.int32)
    for _, group in subject_table.groupby('label', sort=True):
        indices = group.index.to_numpy(int)
        draws = rng.choice(indices, size=(n_boot,len(indices)), replace=True)
        for i, draw in enumerate(draws):
            counts[i] += np.bincount(draw, minlength=len(subject_table))
    return counts

def summarize_vector(values, counts, min_subjects=10):
    """Conditional subject interval; NaN subjects are outside this support."""
    values = np.asarray(values, float)
    valid = np.isfinite(values)
    if not valid.any():
        return dict(estimate=np.nan,ci_low=np.nan,ci_high=np.nan,n_subjects=0,
                    n_boot_valid=0,ci_status='empty_support')
    denominator = counts[:,valid].sum(axis=1)
    numerator = counts[:,valid] @ values[valid]
    draws = np.divide(numerator, denominator, out=np.full(len(counts),np.nan),
                      where=denominator>0)
    good = np.isfinite(draws)
    allowed = valid.sum()>=min_subjects and good.sum()>=np.ceil(.95*len(counts))
    lo, hi = np.quantile(draws[good],[.025,.975]) if allowed else (np.nan,np.nan)
    return dict(estimate=float(values[valid].mean()),ci_low=float(lo),ci_high=float(hi),
                n_subjects=int(valid.sum()),n_boot_valid=int(good.sum()),
                ci_status='conditional_nominal_subject_interval' if allowed else 'insufficient_support')

def summarize(frame, column, subjects, counts, min_subjects=10):
    result = summarize_vector(subject_values(frame,column,subjects),counts,min_subjects)
    valid = frame.loc[np.isfinite(frame[column])]
    return dict(result,n_pairs=len(valid),n_records=valid.idx.nunique(),
                n_target_seeds=valid.target_seed.nunique())

def paired_summary(left, right, subjects, counts, column='D', min_subjects=10):
    a = subject_values(left,column,subjects)
    b = subject_values(right,column,subjects)
    valid = np.isfinite(a)&np.isfinite(b)
    contrast = np.where(valid,a-b,np.nan)
    return summarize_vector(contrast,counts,min_subjects)

def moments(frame, column, planned_weights=None):
    finite = np.isfinite(frame[column].to_numpy(float))
    if not finite.any():
        return np.nan,np.nan,0
    g = frame.loc[finite]
    weights = hierarchy_weights(g) if planned_weights is None else np.asarray(planned_weights)[finite]
    if weights.sum()<=0:
        return np.nan,np.nan,0
    x = g[column].to_numpy(float)
    mean = float(np.average(x,weights=weights))
    variance = float(np.average((x-mean)**2,weights=weights))
    return mean,variance,int(g.subject.nunique())

def planned_components(frame, column, subjects):
    """A_s and M_s for hypothetical completion under the ALL-PLANNED hierarchy.

    A_s=sum planned_weight*observed_effect. M_s=sum planned_weight*unobserved.
    This deliberately differs from reweighting only eligible observations.
    """
    weights = hierarchy_weights(frame)
    observed = frame.pair_eligible.to_numpy(bool)&np.isfinite(frame[column].to_numpy(float))
    raw = frame[column].to_numpy(float)
    a = np.where(observed,raw,0.0)*weights
    missing = (~observed).astype(float)*weights
    t = pd.DataFrame({'subject':frame.subject.to_numpy(),'A':a,'M':missing,'W':weights})
    totals = t.groupby('subject').sum().reindex(subjects.subject)
    require(totals.notna().all().all(), 'Planned frame omitted a subject')
    require(np.allclose(totals.W,1,atol=1e-12,rtol=0), 'Planned subject weights do not sum to one')
    return totals.A.to_numpy(float),totals.M.to_numpy(float),observed

def threshold_of_missing_mean(a, m):
    missing_mass = float(np.mean(m))
    if missing_mass<=0:
        return np.nan
    return -float(np.mean(a))/missing_mass
'''

SETUP = r'''
from pathlib import Path
import atexit
import ast
import hashlib
import importlib.metadata
import json
import os
import platform
import socket
import sys
import time
from datetime import datetime, timezone
from IPython.display import display

ROOT = next((p for p in (Path.cwd(),*Path.cwd().parents)
             if (p/'scripts/build_nb_25_selection_sensitivity.py').is_file()
             and (p/'results/attention_replication20_resume').is_dir()),None)
if ROOT is None:
    raise RuntimeError('Open this notebook inside the Skripsi project workspace.')
PLAN = ROOT/'plans/attention_selection_sensitivity_20261112'
BUILDER = ROOT/'scripts/build_nb_25_selection_sensitivity.py'

def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()

def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

require(digest(BUILDER)==EXPECTED_BUILDER_SHA256,'Notebook/builder source mismatch; do not patch cells directly')
require(digest(PLAN/'analysis_spec.json')==EXPECTED_SPEC_SHA256,'Analysis specification changed')
require(digest(PLAN/'source_pins.json')==EXPECTED_PINS_SHA256,'Input pins changed')
SPEC = json.loads((PLAN/'analysis_spec.json').read_text())
PINS = json.loads((PLAN/'source_pins.json').read_text())
VERSIONS = {k:importlib.metadata.version(k) for k in ('numpy','pandas','matplotlib')}
ANALYSIS_ID = canonical(dict(builder=EXPECTED_BUILDER_SHA256,spec=EXPECTED_SPEC_SHA256,
                             inputs=EXPECTED_PINS_SHA256,versions=VERSIONS,python=platform.python_version()))
OUT = ROOT/'results/attention_selection_sensitivity'/ANALYSIS_ID
OUT.mkdir(parents=True,exist_ok=True)
CHECKS = []

def atomic_json(path,value):
    temp = path.with_name(path.name+'.tmp.'+str(os.getpid()))
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    os.replace(temp,path)

def atomic_csv(path,frame):
    temp = path.with_name(path.name+'.tmp.'+str(os.getpid()))
    frame.to_csv(temp,index=False)
    os.replace(temp,path)

MANIFEST = dict(analysis_id=ANALYSIS_ID,analysis_kind=SPEC['analysis_kind'],
                completion_status='running',analysis_status=SPEC['analysis_status'],
                public_preregistration=False,old_preregistration_changed=False,
                training_performed=False,model_inference_performed=False,
                new_interventions_performed=False,scientific_statistics_computed=True,
                source_pins_sha256=EXPECTED_PINS_SHA256,builder_sha256=EXPECTED_BUILDER_SHA256,
                specification_sha256=EXPECTED_SPEC_SHA256,versions=VERSIONS,
                uncertainty='subject conditional on fitted bank, fixed split, schedule and matching; no seed-population interval',
                ci_multiplicity='new sensitivity intervals are exploratory, nominal and pointwise',
                reproduction_package='on hold; this is not a public reproduction release')

def mark(passed,name,detail=''):
    CHECKS.append(dict(passed=bool(passed),check=name,detail=str(detail)))
    if not passed:
        MANIFEST.update(completion_status='alignment_failed',failed_check=name)
        atomic_csv(OUT/'alignment_checks.csv',pd.DataFrame(CHECKS))
        atomic_json(OUT/'analysis_manifest.json',MANIFEST)
        raise AlignmentError(name+': '+str(detail))

# A live notebook in another kernel must not write into the same analysis output.
LOCK = OUT/'notebook.active.lock'
if LOCK.exists():
    owner = json.loads(LOCK.read_text())
    require(owner['host']==socket.gethostname(),'Output lock belongs to another host')
    if int(owner['pid'])!=os.getpid():
        try:
            os.kill(int(owner['pid']),0)
        except ProcessLookupError:
            LOCK.rename(OUT/('notebook.stale.'+str(time.time_ns())+'.json'))
        else:
            raise RuntimeError('Another notebook kernel owns this output; stop it before resuming.')
atomic_json(LOCK,dict(pid=os.getpid(),host=socket.gethostname(),analysis_id=ANALYSIS_ID))

def release_lock():
    if LOCK.exists():
        owner=json.loads(LOCK.read_text())
        if int(owner['pid'])==os.getpid():
            LOCK.unlink()
atexit.register(release_lock)
atomic_json(OUT/'analysis_manifest.json',MANIFEST)

def stage(name, function):
    directory=OUT/'stages'/name
    directory.mkdir(parents=True,exist_ok=True)
    receipt=directory/'complete.json'
    if receipt.exists():
        saved=json.loads(receipt.read_text())
        mark(saved['analysis_id']==ANALYSIS_ID,'Stage identity '+name)
        for key,expected in saved['sha256'].items():
            mark((directory/key).is_file() and digest(directory/key)==expected,'Stage checksum '+name+'/'+key)
        print('REUSE',name,flush=True)
        return {key[:-4]:pd.read_csv(directory/key) for key in saved['sha256']}
    print('START',name,flush=True)
    try:
        result=function()
    except Exception as error:
        MANIFEST.update(completion_status='stage_failed',failed_stage=name,
                        failure_type=type(error).__name__,failure_message=str(error))
        atomic_csv(OUT/'alignment_checks.csv',pd.DataFrame(CHECKS))
        atomic_json(OUT/'analysis_manifest.json',MANIFEST)
        raise
    hashes={}
    for key,frame in result.items():
        name_csv=key+'.csv'
        atomic_csv(directory/name_csv,frame)
        hashes[name_csv]=digest(directory/name_csv)
    atomic_json(receipt,dict(analysis_id=ANALYSIS_ID,sha256=hashes))
    print('DONE',name,flush=True)
    return result

print('Output:',OUT)
print('CPU analysis of stored tables only. No checkpoint/model import.')
'''

LOAD = r'''
DATA = {}
for cohort,pin in PINS['cohorts'].items():
    print('Verify pinned inputs:',cohort,flush=True)
    for name,item in pin['files'].items():
        path=ROOT/item['path']
        mark(path.is_file(),'Input exists '+cohort+'/'+name)
        mark(digest(path)==item['sha256'],'Input checksum '+cohort+'/'+name)
    paths={name:ROOT/item['path'] for name,item in pin['files'].items()}
    parent=json.loads(paths['analysis_manifest.json'].read_text())
    mark(parent['completion_status']=='complete','Parent completion '+cohort)
    for key in ('design_id','runtime_id','execution_id'):
        mark(parent[key]==pin[key],'Parent '+key+' '+cohort)
    records=pd.read_csv(paths['record_manifest.csv'],dtype={'subject':str,'record_id':str})
    models=pd.read_csv(paths['model_inventory.csv'])
    schedule=pd.read_csv(paths['directed_seed_schedule.csv'])
    schedule['primary_pair']=as_bool(schedule.primary_pair)
    mark(len(records)==pin['n_records'] and records.subject.nunique()==pin['n_subjects'],'Record/subject count '+cohort)
    mark(records.record_id.is_unique and records.idx.is_unique,'Unique recording identity '+cohort)
    mark(len(models)==pin['n_checkpoints']==200 and not models.duplicated(['architecture','seed','fold']).any(),'Model inventory '+cohort)
    mark((records.patch_size==7).all() and (records.fs==100).all(),'Declared temporal-grid metadata '+cohort)
    mark((records.n_patches==(records.n_samples//records.patch_size)).all(),'Patch count '+cohort)
    mark(records.n_patches.ge(1).all() and np.array_equal(records.tail_samples,records.n_samples%records.patch_size),
         'Positive grid and preserved tail '+cohort)
    mark(records.groupby('subject').fold.nunique().eq(1).all(),'One held-out fold per subject '+cohort)
    if cohort=='uci395':
        mark(records.task.eq(0).all(),'SST only; no DST/STCP pooling')
    subjects=records[['subject','label']].drop_duplicates().sort_values('subject').reset_index(drop=True)
    mark(subjects.subject.is_unique,'One diagnosis per subject '+cohort)
    mark(set(models.architecture)==set(SPEC['architectures']),'Expected architectures '+cohort)
    for arm,h in models.groupby('architecture',sort=True):
        mark(set(h.seed)==set(range(20)) and set(h.fold)==set(range(5)) and len(h)==100,
             'Twenty full five-fold seed groups '+cohort+'/'+arm)
    pairs=pd.read_csv(paths['swap_pair_curves.csv'],dtype={'subject':str,'record_id':str})
    for column in BOOL_COLUMNS:
        pairs[column]=as_bool(pairs[column])
    mark(not pairs.duplicated(KEY).any(),'Unique directed pair/replacement '+cohort)
    expected_primary=(pairs.target_seed.ge(3)&pairs.source_seed.ge(3)) if cohort=='newhandpd' else pd.Series(True,index=pairs.index)
    mark(np.array_equal(pairs.primary_pair,expected_primary),'New-seed primary membership '+cohort)
    pairs=pairs.loc[pairs.primary_pair].copy()
    mark(set(pairs.masker)==set(SPEC['maskers']),'Expected replacement rules '+cohort)
    mark(set(pairs.target_seed)==set(pin['primary_training_seeds'])
         and set(pairs.source_seed)==set(pin['primary_training_seeds']),'Pinned primary seed set '+cohort)
    mark((pairs.seed==pairs.target_seed).all() and (pairs.target_seed!=pairs.source_seed).all(),'Target identity and no self-pair '+cohort)
    manifest_columns=['idx','record_id','subject','label','fold','n_patches','n_samples','task']
    joined=pairs.merge(records[manifest_columns],on='idx',suffixes=('','_manifest'),validate='many_to_one',indicator=True)
    mark(joined['_merge'].eq('both').all(),'Pair recording join '+cohort)
    for column in ('record_id','subject','label','fold','n_patches'):
        mark(np.array_equal(joined[column],joined[column+'_manifest']),'Pair/record '+column+' '+cohort)
    for role in ('target','source'):
        model_id='model_id' if role=='target' else 'source_model_id'
        frame=models[['architecture','seed','fold','model_id']].rename(columns={'seed':role+'_seed','model_id':'inventory_model_id'})
        q=pairs.merge(frame,on=['architecture',role+'_seed','fold'],how='left',validate='many_to_one')
        mark(q.inventory_model_id.notna().all() and np.array_equal(q[model_id],q.inventory_model_id),'Pair '+role+' checkpoint '+cohort)
    sp=schedule.loc[schedule.primary_pair,['architecture','target_seed','source_seed']]
    mark(not sp.duplicated().any(),'Unique primary schedule '+cohort)
    q=pairs.merge(sp,on=['architecture','target_seed','source_seed'],how='left',validate='many_to_one',indicator=True)
    mark(q['_merge'].eq('both').all(),'Directed schedule membership '+cohort)
    for arm in SPEC['architectures']:
        g=pairs.loc[pairs.architecture.eq(arm)]
        expected=len(sp.loc[sp.architecture.eq(arm)])
        counts=g.groupby(['idx','masker']).size()
        mark(len(counts)==len(records)*2 and counts.eq(expected).all(),'Complete scheduled support '+cohort+'/'+arm)
    mark(np.array_equal(pairs.pair_eligible,pairs.own_complete & pairs.swap_complete),'Eligibility conjunction '+cohort)
    eligible=pairs.loc[pairs.pair_eligible]
    mark(np.isfinite(eligible[['D','G_own','G_swap','T_own','T_swap','R_own','R_swap']]).all().all(),'Finite complete effects '+cohort)
    mark(np.allclose(eligible.D,eligible.G_own-eligible.G_swap,atol=1e-9,rtol=1e-9),'Stored D algebra '+cohort)
    mark(np.allclose(eligible.G_own,eligible.T_own-eligible.R_own,atol=1e-9,rtol=1e-9)
         and np.allclose(eligible.G_swap,eligible.T_swap-eligible.R_swap,atol=1e-9,rtol=1e-9),'Stored advantages '+cohort)
    mark(eligible[['T_own','T_swap','R_own','R_swap']].ge(-1e-10).all().all(),'Nonnegative absolute-response AOPC '+cohort)
    h_own=(eligible.T_own-eligible.R_own)/(eligible.T_own+eligible.R_own)
    h_swap=(eligible.T_swap-eligible.R_swap)/(eligible.T_swap+eligible.R_swap)
    finite_h=(eligible.T_own+eligible.R_own>SPEC['normalization_floor']) & (eligible.T_swap+eligible.R_swap>SPEC['normalization_floor'])
    mark(np.allclose(eligible.loc[finite_h,'D_H'],(h_own-h_swap).loc[finite_h],atol=1e-9,rtol=1e-9),'Stored normalized contrast '+cohort)
    mark(eligible.loc[np.isfinite(eligible.D_H),'D_H'].abs().le(2+1e-9).all(),'Normalized observed contrast bounds '+cohort)
    mark(np.array_equal(pairs.normalization_eligible,pairs.pair_eligible & np.isfinite(pairs.D_H)),
         'Normalization eligibility '+cohort)
    placebo=pd.read_csv(paths['swap_placebo_pairs.csv'],dtype={'subject':str,'record_id':str})
    for column in ('primary_pair','real_pair_eligible','jsd_match_complete','reference_pair_eligible','joint_eligible'):
        placebo[column]=as_bool(placebo[column])
    placebo=placebo.loc[placebo.primary_pair].copy()
    mark(not placebo.duplicated(KEY+['reference']).any(),'Unique placebo pair '+cohort)
    mark(set(placebo.reference)=={'circular_shift','permutation'},'Expected placebo constructions '+cohort)
    planned_keys=set(pairs[KEY].itertuples(index=False,name=None))
    for reference,h in placebo.groupby('reference',sort=True):
        mark(set(h[KEY].itertuples(index=False,name=None))==planned_keys,
             'Complete planned placebo support '+cohort+'/'+reference)
    pj=placebo.merge(pairs[KEY+IDENTITY+['pair_eligible']],on=KEY,how='outer',suffixes=('','_pair'),validate='many_to_one',indicator=True)
    mark(pj['_merge'].eq('both').all(),'Exact placebo/real planned support '+cohort)
    for column in IDENTITY:
        mark(np.array_equal(pj[column],pj[column+'_pair']),'Placebo '+column+' '+cohort)
    mark(np.array_equal(pj.real_pair_eligible,pj.pair_eligible),'Placebo real eligibility '+cohort)
    mark(np.array_equal(pj.joint_eligible,pj.real_pair_eligible & pj.jsd_match_complete & pj.reference_pair_eligible),'Joint placebo flags '+cohort)
    mark(placebo.loc[placebo.joint_eligible,'jsd_absolute_error'].le(.025+1e-12).all(),'Original placebo JSD caliper '+cohort)
    mark(np.isfinite(placebo.loc[placebo.joint_eligible,'G_real_minus_placebo']).all(),
         'Finite complete placebo effects '+cohort)
    coverage=pd.read_csv(paths['matching_coverage.csv'])
    for row in coverage.itertuples(index=False):
        g=pairs.loc[pairs.architecture.eq(row.architecture)&pairs.masker.eq(row.masker)]
        e=g.loc[g.pair_eligible]
        mark(len(g)==row.n_pairs_planned and len(e)==row.n_pairs_eligible and e.subject.nunique()==row.n_subjects_eligible,
             'Stored coverage '+cohort+'/'+row.architecture+'/'+row.masker)
    DATA[cohort]=dict(paths=paths,pairs=pairs,placebo=placebo,records=records,models=models,
                      subjects=subjects,parent=parent,coverage=coverage,
                      bootstrap=bootstrap_counts(subjects,SPEC['sensitivity_bootstrap']['n_boot'],SPEC['sensitivity_bootstrap']['seed']),
                      original_bootstrap=bootstrap_counts(subjects,SPEC['original_bootstrap']['n_boot'],SPEC['original_bootstrap']['seed']))
atomic_csv(OUT/'alignment_checks.csv',pd.DataFrame(CHECKS))
print('Pinned study tables loaded and aligned. No checkpoint weights or raw signals loaded.')
'''

ANALYSES = r'''
def replay_and_diagnostics(cohort):
    data=DATA[cohort];subjects=data['subjects'];counts=data['original_bootstrap']
    saved=pd.read_csv(data['paths']['primary_mean_D_unadjusted.csv'])
    old_balance=pd.read_csv(data['paths']['eligible_excluded_characteristics.csv'])
    replay=[];balance=[];support=[];tails=[];flow=[]
    for (arm,masker),g in data['pairs'].groupby(['architecture','masker'],sort=True):
        identity=dict(cohort=cohort,architecture=arm,masker=masker)
        e=g.loc[g.pair_eligible].copy();x=g.loc[~g.pair_eligible].copy()
        result=summarize(e,'D',subjects,counts,SPEC['min_ci_subjects'])
        original=saved.loc[saved.architecture.eq(arm)&saved.masker.eq(masker)]
        mark(len(original)==1,'Unique original D row '+str(identity));original=original.iloc[0]
        for column in ('estimate','ci_low','ci_high'):
            mark(np.isclose(result[column],original[column],atol=SPEC['replay_atol'],rtol=SPEC['replay_rtol']),
                 'Replay original D '+column+' '+str(identity),str(result[column])+' / '+str(original[column]))
        mark(result['n_pairs']==original.n_pairs and result['n_subjects']==original.n_subjects,'Replay original D denominators '+str(identity))
        replay.append(dict(**identity,**result,original_estimate=original.estimate,
                           original_ci_low=original.ci_low,original_ci_high=original.ci_high))
        weights=hierarchy_weights(g)
        states={'complete':g.own_complete & g.swap_complete,
                'own_control_only_failed':~g.own_complete & g.swap_complete,
                'transferred_control_only_failed':g.own_complete & ~g.swap_complete,
                'both_controls_failed':~g.own_complete & ~g.swap_complete}
        for state,selector in states.items():
            h=g.loc[selector]
            flow.append(dict(**identity,state=state,n_pairs=len(h),n_records=h.idx.nunique(),
                             n_subjects=h.subject.nunique(),n_pairs_planned=len(g),
                             planned_hierarchical_weight_fraction=float(weights[selector.to_numpy()].sum()/weights.sum())))
        for variable in SPEC['diagnostic_features']:
            for weighting in ('separate_eligible_excluded_hierarchy','planned_hierarchy_conditioned_on_group'):
                if weighting.startswith('separate'):
                    left=moments(e,variable);right=moments(x,variable)
                else:
                    left=moments(e,variable,weights[g.pair_eligible.to_numpy()])
                    right=moments(x,variable,weights[~g.pair_eligible.to_numpy()])
                scale=np.sqrt((left[1]+right[1])/2)
                smd=(left[0]-right[0])/scale if scale>0 else np.nan
                row=dict(**identity,variable=variable,weighting=weighting,
                         eligible_mean=left[0],excluded_mean=right[0],standardized_mean_difference=smd,
                         eligible_subjects=left[2],excluded_subjects=right[2],
                         n_eligible_pairs=len(e),n_excluded_pairs=len(x))
                balance.append(row)
                if weighting.startswith('separate'):
                    previous=old_balance.loc[old_balance.architecture.eq(arm)&old_balance.masker.eq(masker)&old_balance.variable.eq(variable)]
                    mark(len(previous)==1,'Unique saved balance row '+str(identity)+' '+variable)
                    for field in ('eligible_mean','excluded_mean','standardized_mean_difference'):
                        mark(np.isclose(row[field],previous.iloc[0][field],atol=1e-8,rtol=1e-8,equal_nan=True),
                             'Saved balance replay '+field+' '+str(identity)+' '+variable)
            finite=np.isfinite(g[variable])
            values=g.loc[finite,variable].to_numpy(float)
            if len(values):
                # Marginal range diagnostic only; no multidimensional positivity claim.
                lo=float(e[variable].min()) if len(e) else np.nan
                hi=float(e[variable].max()) if len(e) else np.nan
                xv=x[variable].to_numpy(float);valid=np.isfinite(xv)
                outside=valid & ((xv<lo)|(xv>hi)) if np.isfinite(lo) and np.isfinite(hi) else valid
                wx=hierarchy_weights(x.loc[valid]) if valid.any() else np.array([])
                tails.append(dict(**identity,variable=variable,eligible_min=lo,eligible_max=hi,
                                  excluded_outside_marginal_range=int(outside.sum()),
                                  n_excluded_finite=int(valid.sum()),
                                  excluded_weight_fraction_outside=float(np.average(outside[valid],weights=wx)) if wx.sum()>0 else np.nan,
                                  interpretation='Marginal overlap only; not joint positivity or MAR evidence'))
        # Presence/coverage at each nested unit, including entirely excluded cells.
        for unit,keys in [('subject',['subject','label']),('record',['subject','label','idx']),
                          ('target_record',['subject','label','idx','target_seed'])]:
            frame=g.groupby(keys,as_index=False).agg(n_planned=('pair_eligible','size'),n_eligible=('pair_eligible','sum'))
            frame['eligible_fraction']=frame.n_eligible/frame.n_planned
            frame['unit']=unit
            for k,v in identity.items():frame[k]=v
            support.append(frame)
    return dict(baseline_replay=pd.DataFrame(replay),eligibility_characteristics=pd.DataFrame(balance),
                eligibility_flow=pd.DataFrame(flow),marginal_overlap=pd.DataFrame(tails),
                nested_support=pd.concat(support,ignore_index=True))

def selection_scenarios(cohort):
    data=DATA[cohort];subjects=data['subjects'];counts=data['bootstrap']
    scenarios=[];coefficients=[];bounds=[];subject_rows=[]
    for (arm,masker),g in data['pairs'].groupby(['architecture','masker'],sort=True):
        identity=dict(cohort=cohort,architecture=arm,masker=masker)
        for endpoint in ('D','D_H'):
            a,m,observed=planned_components(g,endpoint,subjects)
            A=float(a.mean());M=float(m.mean());known=1-M
            anchor=summarize(g.loc[g.pair_eligible],endpoint,subjects,counts,SPEC['min_ci_subjects'])
            tip=threshold_of_missing_mean(a,m)
            row=dict(**identity,endpoint=endpoint,eligible_hierarchy_estimate=anchor['estimate'],
                     observed_planned_weight_contribution=A,missing_planned_weight_mass=M,
                     observed_planned_weight_mass=known,
                     observed_mean_conditioned_on_planned_observed_mass=A/known if known>0 else np.nan,
                     assumed_missing_mean_for_zero=tip,
                     n_planned_pairs=len(g),n_observed_finite_pairs=int(observed.sum()),
                     interpretation='Hypothetical completion estimand; missing-effect mean is not estimated')
            # Tipping-point distribution resamples whole subjects; no finite ratio if M*=0.
            aa=(counts@a)/counts.sum(axis=1);mm=(counts@m)/counts.sum(axis=1)
            tips=np.divide(-aa,mm,out=np.full(len(counts),np.nan),where=mm>0)
            finite=np.isfinite(tips)
            allowed=len(subjects)>=SPEC['min_ci_subjects'] and finite.sum()>=.95*len(counts)
            row['tipping_ci_low'],row['tipping_ci_high']=(np.quantile(tips[finite],[.025,.975]) if allowed else (np.nan,np.nan))
            row['tipping_n_boot_valid']=int(finite.sum())
            row['tipping_ci_status']='conditional_nominal_ratio_interval' if allowed else 'undefined_or_insufficient_finite_ratios'
            coefficients.append(row)
            grid=SPEC['raw_D_missing_mean_grid'] if endpoint=='D' else SPEC['normalized_missing_mean_grid']
            for assumed in grid:
                result=summarize_vector(a+m*assumed,counts,SPEC['min_ci_subjects'])
                scenarios.append(dict(**identity,endpoint=endpoint,assumed_missing_mean=assumed,**result,
                                      scenario_role='Illustrative sensitivity coordinate, not an estimated missing effect'))
            for i,s in subjects.iterrows():
                subject_rows.append(dict(**identity,endpoint=endpoint,subject=s.subject,label=int(s.label),
                                         observed_planned_contribution=float(a[i]),missing_planned_mass=float(m[i])))
            if endpoint=='D_H':
                require(np.abs(g.loc[observed,endpoint]).le(2+1e-9).all(),'Observed normalized effect outside theoretical range')
                lower=summarize_vector(a-2*m,counts,SPEC['min_ci_subjects'])
                upper=summarize_vector(a+2*m,counts,SPEC['min_ci_subjects'])
                bounds.append(dict(**identity,endpoint='D_H',identification_lower=lower['estimate'],
                                   identification_upper=upper['estimate'],lower_endpoint_ci_low=lower['ci_low'],
                                   lower_endpoint_ci_high=lower['ci_high'],upper_endpoint_ci_low=upper['ci_low'],
                                   upper_endpoint_ci_high=upper['ci_high'],
                                   outer_uncertainty_envelope_low=lower['ci_low'],outer_uncertainty_envelope_high=upper['ci_high'],
                                   missing_planned_mass=M,n_subjects=len(subjects),
                                   assumption='Every planned pair has a hypothetical completed-control D_H defined with denominator above the original floor; missing D_H in [-2,2]',
                                   uncertainty='Bootstrap endpoint intervals and descriptive outer envelope, not a calibrated simultaneous confidence set',
                                   interpretation='Bounded sensitivity for normalized hypothetical estimand, not a bound on raw primary D'))
    return dict(tipping_points=pd.DataFrame(coefficients),missing_mean_scenarios=pd.DataFrame(scenarios),
                normalized_bounds=pd.DataFrame(bounds),subject_planned_components=pd.DataFrame(subject_rows))

def dose_diagnostics(cohort):
    data=DATA[cohort];pairs=data['pairs'];subjects=data['subjects'];counts=data['bootstrap']
    # Stream the large table, storing one compact accumulator per planned pair.
    lookup={tuple(row[k] for k in KEY):row for row in pairs.to_dict('records')}
    accum={};fractions=[.05,.10,.20,.30]
    path=data['paths']['swap_dose_per_background.csv']
    for chunk_index,chunk in enumerate(pd.read_csv(path,chunksize=SPEC['dose_chunk_rows'])):
        desired=(chunk.target_seed.ge(3)&chunk.source_seed.ge(3)) if cohort=='newhandpd' else pd.Series(True,index=chunk.index)
        declared=as_bool(chunk.primary_pair)
        mark(np.array_equal(desired,declared),'Dose primary membership '+cohort+' chunk '+str(chunk_index))
        chunk=chunk.loc[desired]
        if chunk.empty:continue
        gap=np.abs(chunk.own_rms-chunk.transferred_rms)/np.maximum(np.maximum(chunk.own_rms,chunk.transferred_rms),1e-8)
        mark(np.isfinite(gap).all() and np.allclose(gap,chunk.relative_dose_gap,atol=1e-10,rtol=1e-8),
             'Dose-gap formula '+cohort+' chunk '+str(chunk_index))
        geom=as_bool(chunk.identical_geometry)
        mark(np.array_equal(geom,chunk.own_run_lengths.astype(str).eq(chunk.transferred_run_lengths.astype(str))),
             'Direct geometry flags '+cohort+' chunk '+str(chunk_index))
        for row in chunk.itertuples(index=False):
            key=tuple(getattr(row,k) for k in KEY)
            require(key in lookup,'Dose pair absent from planned pair table')
            p=lookup[key]
            for field in IDENTITY:
                require(getattr(row,field)==p[field],'Dose metadata mismatch: '+field)
            j=int(np.argmin(np.abs(np.asarray(fractions)-row.requested_fraction)))
            require(abs(fractions[j]-row.requested_fraction)<1e-12,'Unexpected intervention budget')
            repeats=1 if row.masker=='train_median' else 5
            require(0<=int(row.donor_repeat)<repeats,'Unexpected donor-repeat identity')
            require(int(row.n_masked)==max(1,int(np.ceil(fractions[j]*p['n_patches']))),'Patch budget mismatch')
            bit=1<<(j*repeats+int(row.donor_repeat))
            state=accum.setdefault(key,[0,0.0,0.0,0.0,True])
            require(not (state[0]&bit),'Duplicate pair/budget/background dose point')
            state[0]|=bit;state[1]=max(state[1],float(row.relative_dose_gap))
            state[2]+=float(row.mask_jaccard);state[3]+=float(row.transferred_rms)
            state[4]=state[4] and (str(row.own_run_lengths)==str(row.transferred_run_lengths))
        print('Dose table chunk',cohort,chunk_index+1,flush=True)
    mark(set(accum)==set(lookup),'Dose/pair key intersection '+cohort)
    geometry=[]
    for key,state in accum.items():
        p=lookup[key];n=4 if p['masker']=='train_median' else 20
        require(state[0]==(1<<n)-1,'Incomplete budget/background grid in dose table')
        require(np.isclose(state[1],p['max_relative_dose_gap'],atol=1e-10,rtol=1e-8),'Dose maximum differs from pair summary')
        require(np.isclose(state[2]/n,p['mean_mask_jaccard'],atol=1e-10,rtol=1e-8),'Mask overlap differs from pair summary')
        require(np.isclose(state[3]/n,p['mean_requested_rms'],atol=1e-10,rtol=1e-8),'Requested RMS is not transferred-RMS mean')
        geometry.append(dict(zip(KEY,key),identical_geometry_all_points=state[4],n_points=n))
    geometry=pd.DataFrame(geometry)
    pairs=pairs.merge(geometry,on=KEY,validate='one_to_one')
    mark(np.array_equal(pairs.dose_matched_pair,pairs.pair_eligible & pairs.max_relative_dose_gap.le(SPEC['original_dose_caliper'])),
         'Original five-percent dose gate '+cohort)
    contrasts=[];estimates=[]
    old=pd.read_csv(data['paths']['secondary_mean_contrasts.csv'])
    for (arm,masker),g in pairs.groupby(['architecture','masker'],sort=True):
        identity=dict(cohort=cohort,architecture=arm,masker=masker)
        base=g.loc[g.pair_eligible].copy()
        for caliper in SPEC['dose_calipers']:
            restricted=base.loc[base.max_relative_dose_gap.le(caliper)].copy()
            common_subjects=base.loc[base.subject.isin(restricted.subject)]
            cells=restricted[['subject','idx','target_seed']].drop_duplicates()
            common_cells=base.merge(cells,on=['subject','idx','target_seed'],how='inner',validate='many_to_one')
            for support,h in [('all_eligible',base),('same_subjects',common_subjects),
                              ('same_subject_record_targets',common_cells),('dose_restricted',restricted)]:
                for endpoint in ('D','D_H'):
                    result=summarize(h,endpoint,subjects,counts,SPEC['min_ci_subjects'])
                    estimates.append(dict(**identity,caliper=caliper,support=support,endpoint=endpoint,**result))
            for label,reference in [('restricted_minus_same_subjects',common_subjects),
                                     ('restricted_minus_same_subject_record_targets',common_cells)]:
                for endpoint in ('D','D_H'):
                    result=paired_summary(restricted,reference,subjects,counts,endpoint,SPEC['min_ci_subjects'])
                    contrasts.append(dict(**identity,caliper=caliper,contrast=label,endpoint=endpoint,**result,
                                          n_restricted_pairs=len(restricted),n_reference_pairs=len(reference),
                                          interpretation='Paired common-support contrast; dose and remaining within-cell selection are not isolated causally'))
            if caliper==SPEC['original_dose_caliper']:
                previous=old.loc[old.architecture.eq(arm)&old.masker.eq(masker)&old.scenario.eq('dose_gap_at_most_5percent')&old.endpoint.eq('D')]
                mark(len(previous)==1,'Unique old dose sensitivity '+str(identity))
                value=summarize(restricted,'D',subjects,data['original_bootstrap'],SPEC['min_ci_subjects'])
                for column in ('estimate','ci_low','ci_high'):
                    mark(np.isclose(value[column],previous.iloc[0][column],atol=1e-8,rtol=1e-8,equal_nan=True),
                         'Original dose sensitivity replay '+column+' '+str(identity))
    return dict(dose_support_estimates=pd.DataFrame(estimates),dose_support_contrasts=pd.DataFrame(contrasts),
                dose_geometry_per_pair=pairs[KEY+['subject','record_id','pair_eligible','max_relative_dose_gap','mean_mask_jaccard',
                                                  'mean_requested_rms','identical_geometry_all_points','n_points']])

def placebo_common_support(cohort):
    data=DATA[cohort];subjects=data['subjects'];counts=data['bootstrap'];estimates=[]
    real=data['pairs']
    for (arm,masker,reference),r in data['placebo'].groupby(['architecture','masker','reference'],sort=True):
        identity=dict(cohort=cohort,architecture=arm,masker=masker,reference=reference)
        joined=r.loc[r.joint_eligible,KEY+['G_real_minus_placebo']].merge(real,on=KEY,how='left',validate='one_to_one')
        mark(joined.pair_eligible.all(),'Eligible real/plausible reference intersection '+str(identity))
        joined['G_placebo']=joined.G_swap-joined.G_real_minus_placebo
        base=real.loc[real.architecture.eq(arm)&real.masker.eq(masker)&real.pair_eligible]
        for support,g,columns in [('real_complete',base,('D','G_own','G_swap')),
                                  ('real_placebo_intersection',joined,('D','G_own','G_swap','G_placebo','G_real_minus_placebo'))]:
            for endpoint in columns:
                value=summarize(g,endpoint,subjects,counts,SPEC['min_ci_subjects'])
                estimates.append(dict(**identity,support=support,endpoint=endpoint,**value,
                                      interpretation='Different estimands on explicit supports; no isolated comparator-choice effect'))
        old=pd.read_csv(data['paths']['placebo_contrasts.csv'])
        previous=old.loc[old.architecture.eq(arm)&old.masker.eq(masker)&old.reference.eq(reference)]
        mark(len(previous)==1,'Unique saved placebo contrast '+str(identity))
        result=summarize(joined,'G_real_minus_placebo',subjects,data['original_bootstrap'],SPEC['min_ci_subjects'])
        for column in ('estimate','ci_low','ci_high'):
            mark(np.isclose(result[column],previous.iloc[0][column],atol=1e-8,rtol=1e-8,equal_nan=True),
                 'Original placebo replay '+column+' '+str(identity))
    return dict(common_support_placebo=pd.DataFrame(estimates))
'''

FINISH = r'''
import matplotlib.pyplot as plt

TABLES={}
for cohort,parts in RESULTS.items():
    for part in parts.values():
        for name,frame in part.items():
            if 'cohort' not in frame:
                frame=frame.assign(cohort=cohort)
            TABLES.setdefault(name,[]).append(frame)
TABLES={name:pd.concat(frames,ignore_index=True) for name,frames in TABLES.items()}
for name,frame in TABLES.items():
    atomic_csv(OUT/(name+'.csv'),frame)

FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
FEATURE_LABELS={'duration_seconds':'Recording duration (s)','n_patches':'Patch count','confidence':'Target confidence',
                'normalized_entropy':'Normalized attention entropy','max_mass':'Maximum attention mass',
                'mean_requested_rms':'Mean transferred-mask RMS','max_relative_dose_gap':'Maximum relative RMS gap',
                'mean_mask_jaccard':'Mean mask overlap (Jaccard)','label':'PD label'}
COHORT_LABELS={'newhandpd':'NewHandPD','uci395':'UCI-SST'}

def save_figure(fig,name):
    for extension in ('pdf','svg'):
        fig.savefig(FIG/(name+'.'+extension),bbox_inches='tight')
    plt.close(fig)

for cohort in SPEC['cohorts']:
    b=TABLES['eligibility_characteristics']
    b=b.loc[b.cohort.eq(cohort)&b.weighting.eq('separate_eligible_excluded_hierarchy')]
    fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
    for ax,((arm,mask),g) in zip(axes.flat,b.groupby(['architecture','masker'],sort=True)):
        ax.barh(g.variable.map(FEATURE_LABELS),g.standardized_mean_difference,color='#248D77')
        ax.axvline(0,color='0.4',lw=.8)
        ax.set_title(('BiGRU' if arm=='gru' else 'BiMamba-2')+' / '+('Donor' if mask=='train_donor' else 'Median'))
        ax.set_xlabel('Eligible minus excluded standardized mean difference')
    fig.suptitle(COHORT_LABELS[cohort]+' — observed selection characteristics (descriptive)')
    save_figure(fig,cohort+'_selection_characteristics')
    scenarios=TABLES['missing_mean_scenarios']
    scenarios=scenarios.loc[scenarios.cohort.eq(cohort)&scenarios.endpoint.eq('D')]
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for ax,((arm,mask),g) in zip(axes.flat,scenarios.groupby(['architecture','masker'],sort=True)):
        g=g.sort_values('assumed_missing_mean')
        ax.plot(g.assumed_missing_mean,g.estimate,color='#173D35')
        ax.fill_between(g.assumed_missing_mean,g.ci_low,g.ci_high,color='#248D77',alpha=.2)
        ax.axhline(0,color='0.4',lw=.8);ax.axvline(0,color='0.6',lw=.8,ls=':')
        ax.set_title(('BiGRU' if arm=='gru' else 'BiMamba-2')+' / '+('Donor' if mask=='train_donor' else 'Median'))
        ax.set_xlabel('Assumed missing-pair mean D (logit-AOPC)')
        ax.set_ylabel('Hypothetical all-planned mean D')
    fig.suptitle(COHORT_LABELS[cohort]+' — hypothetical completion across assumed missing effects')
    save_figure(fig,cohort+'_raw_D_sensitivity')
    dose=TABLES['dose_support_estimates']
    dose=dose.loc[dose.cohort.eq(cohort)&dose.endpoint.eq('D')]
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    styles={'dose_restricted':('#173D35','Dose-restricted'),
            'same_subjects':('#964F79','All eligible on retained subjects'),
            'same_subject_record_targets':('#C48A3A','All eligible on retained record-targets')}
    for ax,((arm,mask),g) in zip(axes.flat,dose.groupby(['architecture','masker'],sort=True)):
        for support,(color,label) in styles.items():
            h=g.loc[g.support.eq(support)].sort_values('caliper')
            y=h.estimate.to_numpy(float);lo=h.ci_low.to_numpy(float);hi=h.ci_high.to_numpy(float)
            ax.plot(h.caliper,y,marker='o',ms=3,color=color,label=label,lw=1)
            ax.vlines(h.caliper,lo,hi,color=color,lw=1,alpha=.8)
        ax.axhline(0,color='0.5',lw=.8);ax.set_xscale('log')
        ax.set_title(('BiGRU' if arm=='gru' else 'BiMamba-2')+' / '+('Donor' if mask=='train_donor' else 'Median'))
        ax.set_xlabel('Maximum relative own–transferred RMS gap')
        ax.set_ylabel('Mean D (logit-AOPC)')
    handles,legend=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,legend,loc='outside lower center',ncol=1)
    fig.suptitle(COHORT_LABELS[cohort]+' — dose and support sensitivities; nominal subject intervals')
    save_figure(fig,cohort+'_dose_support')

mark(all(row['passed'] for row in CHECKS),'All recorded alignment checks pass')
atomic_csv(OUT/'alignment_checks.csv',pd.DataFrame(CHECKS))
outputs={str(p.relative_to(OUT)):digest(p) for p in sorted(OUT.rglob('*'))
         if p.is_file() and p.name not in ('analysis_manifest.json','notebook.active.lock')
         and '.tmp.' not in p.name}
MANIFEST.update(completion_status='complete',completed_utc=datetime.now(timezone.utc).isoformat(),
                outputs_sha256=outputs,primary_results_overwritten=False,
                n_new_primary_tests=0,analysis_notes='No MAR correction, causal identification, new training or inference claimed')
atomic_json(OUT/'analysis_manifest.json',MANIFEST)
release_lock()
print('COMPLETE:',OUT)
print('Send analysis_manifest.json, alignment_checks.csv, baseline_replay.csv, tipping_points.csv,')
print('normalized_bounds.csv, dose_support_estimates.csv, dose_support_contrasts.csv,')
print('common_support_placebo.csv, eligibility_characteristics.csv and figures/.')
print('Interpretation remains exploratory. The primary results and manuscript are unchanged.')
display(TABLES['tipping_points'])
display(TABLES['normalized_bounds'])
'''


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_once(path, content):
    if path.exists():
        if path.read_text() != content:
            raise FileExistsError(f"Refusing to overwrite an existing file: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def make_notebook():
    spec_text=json.dumps(SPEC,indent=2)+"\n"
    pins=PLAN/'source_pins.json'
    if not pins.is_file():
        raise FileNotFoundError('Prepare the documented source pins before building.')
    spec_hash=hashlib.sha256(spec_text.encode()).hexdigest()
    binding=(f"EXPECTED_BUILDER_SHA256 = {sha(Path(__file__))!r}\n"
             f"EXPECTED_SPEC_SHA256 = {spec_hash!r}\n"
             f"EXPECTED_PINS_SHA256 = {sha(pins)!r}\n")
    cells=[
        nbf.v4.new_markdown_cell("""# 25 — Selection and dose sensitivity from stored replication outputs

Tambahan eksploratori setelah hasil replikasi diketahui. Ini bukan preregistrasi
baru dan tidak mengubah rencana historis. Tidak ada training, inference model,
intervensi baru, akses sinyal mentah, atau pemuatan checkpoint.

**Notebook lama tidak diubah.** Kode notebook ini dibentuk melalui builder terpisah.
Paket reproduksi publik ditunda. Jalankan dengan kernel Python 3.11 proyek.

Urutan: alignment → replay estimator lama → diagnosis seleksi → skenario untuk
pasangan tanpa kontrol lengkap → sensitivitas dosis → irisan support plasebo.
Hasil baru tidak otomatis menyatakan bias telah dikoreksi.
"""),
        nbf.v4.new_markdown_cell("""## Estimand dan asumsi

Estimasi utama lama memakai sumber dalam target, target dalam rekaman, dan rekaman
dalam subjek dengan bobot subjek sama pada support eligible. Ia dipertahankan.

Skenario tambahan memakai hierarki **seluruh pasangan terencana**, termasuk sel
tanpa pasangan eligible. Untuk subjek s, A_s adalah kontribusi efek yang teramati
dengan bobot terencana. M_s adalah massa bobot efek yang belum teramati. Skenario
memenuhi theta(c) = mean_s(A_s + M_s*c). Parameter c adalah asumsi rerata efek
yang belum tersedia. Ia tidak diestimasi dan tidak diasumsikan MAR.

Untuk D mentah, tidak ada batas universal. Koordinat grid hanya ilustrasi.
Untuk D_H, rentang [-2,2] memberi sensitivitas terbatas **dengan asumsi** efek
hipotetis dari kontrol lengkap terdefinisi dan denominator melewati floor.
Rentang ini bukan bound bagi endpoint primer D. Interval endpoint bound dan
envelope bootstrap bukan confidence set simultan yang terkalibrasi.

Semua interval baru nominal dan bersyarat pada bank, split, jadwal, dan matching.
Tidak ada pengujian primer baru atau pemilihan setting berdasarkan signifikansi.
"""),
        nbf.v4.new_code_cell(HELPERS),
        nbf.v4.new_code_cell(binding+SETUP),
        nbf.v4.new_markdown_cell("""## Alignment sumber

Hash input dipatok ke completed resume runs. Identitas subjek, rekaman, fold,
target/source, jadwal, dan grid temporal harus konsisten. Ketidakselarasan
menghentikan notebook; jangan melonggarkan gate untuk melewatinya.
"""),
        nbf.v4.new_code_cell(LOAD),
        nbf.v4.new_markdown_cell("""## Replay estimator dan diagnosis seleksi

Mean dan CI D lama dihitung kembali sebagai pemeriksaan alignment, bukan sebagai
hasil primer baru. Diagnosis membandingkan eligible–excluded dengan hierarki
masing-masing serta bobot terencana. Pemeriksaan rentang variabel bersifat
marginal dan tidak membuktikan overlap multivariat atau MAR.
"""),
        nbf.v4.new_code_cell(ANALYSES),
        nbf.v4.new_code_cell("RESULTS = {cohort:{} for cohort in SPEC['cohorts']}\nfor cohort in SPEC['cohorts']:\n    RESULTS[cohort]['diagnostics'] = stage(cohort+'/diagnostics',lambda cohort=cohort: replay_and_diagnostics(cohort))\n    display(RESULTS[cohort]['diagnostics']['baseline_replay'])"),
        nbf.v4.new_markdown_cell("""## Selection sensitivity berbasis asumsi

Hasil pada seluruh pasangan belum teridentifikasi. Skenario ini menunjukkan
asumsi efek excluded yang diperlukan untuk mengubah mean hipotetis terencana.
Tipping point bukan estimasi efek excluded. Gunakan bobot hierarkis, bukan
proporsi pasangan mentah. Kasus denominator/normalisasi tidak terdefinisi turut
masuk massa yang belum diketahui pada D_H.
"""),
        nbf.v4.new_code_cell("for cohort in SPEC['cohorts']:\n    RESULTS[cohort]['selection'] = stage(cohort+'/selection',lambda cohort=cohort: selection_scenarios(cohort))\n    display(RESULTS[cohort]['selection']['tipping_points'])"),
        nbf.v4.new_markdown_cell("""## Dosis, ketidakpastian dan komposisi support

Tabel dosis besar dibaca per chunk. Gate asli 5% diverifikasi tanpa diubah.
Grid sensitivitas dikunci sebelum hasil tambahan ini dijalankan. Perbandingan
mempertahankan subjek yang sama, lalu sel subjek–rekaman–target yang sama.
Perbedaan masih dapat mencakup seleksi sumber dalam sel dan perubahan dosis.
Tidak ada klaim bahwa kedua komponen berhasil diisolasi secara kausal.

Tahap selesai disimpan beserta checksum. Setelah interrupt/force close, Run All
memverifikasi input dan memakai ulang tahap yang lengkap. Tahap yang belum
memiliki receipt lengkap dihitung ulang. Jangan menjalankan dua kernel bersamaan.
"""),
        nbf.v4.new_code_cell("for cohort in SPEC['cohorts']:\n    RESULTS[cohort]['dose'] = stage(cohort+'/dose',lambda cohort=cohort: dose_diagnostics(cohort))"),
        nbf.v4.new_markdown_cell("""## Perbandingan plasebo pada support yang dinyatakan

Ranking nyata, plasebo, dan keuntungan own–transfer diringkas pada irisan pasangan
eligible yang sama. Dibandingkan pula dengan support real-complete. Ini membantu
menilai perubahan populasi pembandingan. Hasil positif terhadap acak terpadan
tidak otomatis menunjukkan informasi khusus sumber atau faithfulness universal.
"""),
        nbf.v4.new_code_cell("for cohort in SPEC['cohorts']:\n    RESULTS[cohort]['placebo'] = stage(cohort+'/placebo',lambda cohort=cohort: placebo_common_support(cohort))"),
        nbf.v4.new_markdown_cell("""## Tabel, grafik dan completion status

Hasil baru ditulis pada namespace terpisah. Manuskrip dan sumber hasil lama
tidak diperbarui otomatis. Kirim artefak yang disebutkan pada keluaran akhir
untuk pemeriksaan sebelum interpretasi atau revisi paper.
"""),
        nbf.v4.new_code_cell(FINISH),
    ]
    nb=nbf.v4.new_notebook(cells=cells)
    nb.metadata={'kernelspec':{'display_name':'Python 3.11 (project)','language':'python','name':'python3'},
                 'language_info':{'name':'python','version':'3.11'},
                 'analysis_status':SPEC['analysis_status'],'builder':'scripts/build_nb_25_selection_sensitivity.py'}
    for i,cell in enumerate(nb.cells):
        if cell.cell_type=='code':ast.parse(cell.source,filename=f'notebook25_cell_{i}')
    nbf.validate(nb)
    return nb,spec_text


def self_test():
    # Only helper functions and constructed records; no project data or outputs.
    # Exercise the actual loader expression without loading any study table.
    paths_assignment=next(node for node in ast.walk(ast.parse(LOAD))
                          if isinstance(node,ast.Assign) and any(
                              isinstance(target,ast.Name) and target.id=='paths' for target in node.targets))
    path_scope={'ROOT':Path('/synthetic-root'),
                'pin':{'files':{'manifest':{'path':'fake/manifest.json'},
                                'pairs':{'path':'fake/pairs.csv'}}}}
    exec(compile(ast.Module(body=[paths_assignment],type_ignores=[]),'synthetic_loader_paths','exec'),path_scope)
    assert path_scope['paths']=={'manifest':Path('/synthetic-root/fake/manifest.json'),
                                 'pairs':Path('/synthetic-root/fake/pairs.csv')}
    print('Synthetic loader-path regression check passed.')
    space={}
    exec(compile(HELPERS,'selection_synthetic_helpers','exec'),space)
    pd,np=space['pd'],space['np']
    data=pd.DataFrame([
        dict(subject='A',label=0,idx=0,target_seed=3,source_seed=4,D=4.,D_H=1.,pair_eligible=True),
        dict(subject='A',label=0,idx=0,target_seed=3,source_seed=5,D=np.nan,D_H=np.nan,pair_eligible=False),
        dict(subject='A',label=0,idx=1,target_seed=3,source_seed=4,D=np.nan,D_H=np.nan,pair_eligible=False),
        dict(subject='A',label=0,idx=1,target_seed=3,source_seed=5,D=np.nan,D_H=np.nan,pair_eligible=False),
        dict(subject='B',label=1,idx=2,target_seed=3,source_seed=4,D=2.,D_H=-1.,pair_eligible=True),
        dict(subject='B',label=1,idx=2,target_seed=3,source_seed=5,D=2.,D_H=-1.,pair_eligible=True),
    ])
    subjects=pd.DataFrame({'subject':['A','B'],'label':[0,1]})
    observed=data.loc[data.pair_eligible]
    conditional=space['subject_values'](observed,'D',subjects)
    assert np.allclose(conditional,[4.,2.]) and np.isclose(conditional.mean(),3.)
    a,m,valid=space['planned_components'](data,'D',subjects)
    assert np.allclose(a,[1.,2.]) and np.allclose(m,[.75,0.])
    assert np.isclose(a.mean(),1.5) and np.isclose(m.mean(),.375)
    assert np.isclose(space['threshold_of_missing_mean'](a,m),-4.)
    assert np.isclose(np.mean(a+m*(-4)),0.)
    assert not np.isclose(a.mean()/(1-m.mean()),conditional.mean())
    counts=space['bootstrap_counts'](subjects,100,2502)
    assert counts.shape==(100,2) and (counts==1).all()
    result=space['summarize_vector'](a+m*(-4),counts,min_subjects=2)
    assert np.isclose(result['estimate'],0) and np.isclose(result['ci_low'],0)
    # Identical pair sets give zero paired contrast; missing subjects stay missing.
    pair=space['paired_summary'](observed,observed,subjects,counts,min_subjects=2)
    assert pair['estimate']==0 and pair['ci_low']==0 and pair['ci_high']==0
    ah,mh,_=space['planned_components'](data,'D_H',subjects)
    lower,upper=np.mean(ah-2*mh),np.mean(ah+2*mh)
    for c in np.linspace(-2,2,21):assert lower-1e-12<=np.mean(ah+mh*c)<=upper+1e-12
    # A wholly unobserved subject is preserved by all-planned sensitivity.
    extra=pd.DataFrame([dict(subject='C',label=1,idx=3,target_seed=3,source_seed=4,D=np.nan,D_H=np.nan,pair_eligible=False)])
    table=pd.concat([subjects,pd.DataFrame({'subject':['C'],'label':[1]})],ignore_index=True)
    aa,mm,_=space['planned_components'](pd.concat([data,extra],ignore_index=True),'D',table)
    assert aa[-1]==0 and mm[-1]==1
    # Constant/missing dimensions must not generate bogus nonzero SMDs.
    assert np.isnan(space['moments'](data.assign(absent=np.nan),'absent')[0])
    try:space['as_bool'](pd.Series(['True','unknown']))
    except space['AlignmentError']:pass
    else:raise AssertionError('Malformed boolean was accepted')
    print('Synthetic helper checks passed. No study artifact was opened or analyzed.')
    synthetic_pipeline_test(space)


def synthetic_pipeline_test(space):
    """Exercise the table joins and streamed dose path using temporary fake CSVs."""
    import contextlib
    import io
    import tempfile

    pd,np=space['pd'],space['np']
    spec=dict(SPEC,min_ci_subjects=2,dose_chunk_rows=71)
    checks=[]
    def mark(condition,name,detail=''):
        if not bool(condition):raise AssertionError(name+': '+str(detail))
        checks.append(name)
    space.update(SPEC=spec,DATA={},mark=mark)
    exec(compile(ANALYSES,'synthetic_selection_stages','exec'),space)
    subjects=pd.DataFrame({'subject':['fake'+str(i) for i in range(12)],'label':[0]*6+[1]*6})
    counts=space['bootstrap_counts'](subjects,100,2102)
    sensitivity_counts=space['bootstrap_counts'](subjects,100,2502)
    directions=[(3,4),(3,5),(4,3),(4,5)]
    pair_rows=[];dose_rows=[];placebo_rows=[]
    for i,subject in subjects.iterrows():
        for a,arm in enumerate(spec['architectures']):
            for m,masker in enumerate(spec['maskers']):
                for j,(target,source) in enumerate(directions):
                    eligible=(i+j+a+m)%5!=0
                    own=2+.05*i+.02*j;swap=1.5+.03*i+.01*j
                    ro=.6+.005*i;rs=.4+.003*i
                    d=(own-ro)-(swap-rs)
                    dh=(own-ro)/(own+ro)-(swap-rs)/(swap+rs)
                    gap=[.01,.04,.08,.15,.4,.75][(i+j)%6]
                    own_rms=1+.1*i;transfer_rms=own_rms*(1-gap)
                    identity=dict(architecture=arm,idx=i,target_seed=target,source_seed=source,masker=masker,
                                  model_id=arm+str(target)+'fold0',source_model_id=arm+str(source)+'fold0',
                                  fold=0,record_id='fake-record-'+str(i),subject=subject.subject,label=int(subject.label))
                    row=dict(**identity,primary_pair=True,pair_eligible=eligible,
                             own_complete=eligible or j%2==0,swap_complete=eligible or j%2!=0,
                             T_own=own,T_swap=swap,R_own=ro if eligible else np.nan,R_swap=rs if eligible else np.nan,
                             G_own=own-ro if eligible else np.nan,G_swap=swap-rs if eligible else np.nan,
                             D=d if eligible else np.nan,D_H=dh if eligible else np.nan,
                             duration_seconds=1+.1*i,n_patches=21,confidence=.6+.02*i,
                             normalized_entropy=.4+.02*j,max_mass=.1+.01*i,
                             max_relative_dose_gap=gap,mean_mask_jaccard=.5,
                             mean_requested_rms=transfer_rms,dose_matched_pair=eligible and gap<=.05)
                    pair_rows.append(row)
                    for fraction in (.05,.10,.20,.30):
                        k=max(1,int(np.ceil(21*fraction)))
                        for repeat in range(1 if masker=='train_median' else 5):
                            own_geometry=str([k]);other_geometry=str([k] if j%2 or k==1 else [k-1,1])
                            dose_rows.append(dict(**identity,primary_pair=True,requested_fraction=fraction,
                                                  donor_repeat=repeat,own_rms=own_rms,transferred_rms=transfer_rms,
                                                  relative_dose_gap=gap,own_run_lengths=own_geometry,
                                                  transferred_run_lengths=other_geometry,
                                                  identical_geometry=own_geometry==other_geometry,
                                                  mask_jaccard=.5,n_masked=k))
                    for reference in ('circular_shift','permutation'):
                        joint=eligible and (i+j)%3!=0
                        placebo_rows.append(dict(**identity,reference=reference,joint_eligible=joint,
                                                 G_real_minus_placebo=.1+.01*i if joint else np.nan))
    pairs=pd.DataFrame(pair_rows);placebo=pd.DataFrame(placebo_rows)

    def independent_original_summary(frame,column):
        # Direct row-weighted original implementation, independent of subject_values.
        h=frame.loc[np.isfinite(frame[column])]
        if h.empty:return dict(estimate=np.nan,ci_low=np.nan,ci_high=np.nan,n_pairs=0,n_subjects=0)
        weights=1/(h.groupby('subject').idx.transform('nunique').to_numpy(float)
                   *h.groupby(['subject','idx']).target_seed.transform('nunique').to_numpy(float)
                   *h.groupby(['subject','idx','target_seed']).source_seed.transform('nunique').to_numpy(float))
        values=h[column].to_numpy(float)
        indices=np.array([subjects.subject.tolist().index(s) for s in h.subject])
        draws=[]
        for count in counts:
            w=weights*count[indices]
            draws.append(np.average(values,weights=w) if w.sum()>0 else np.nan)
        finite=np.isfinite(draws)
        allowed=h.subject.nunique()>=2 and finite.sum()>=.95*len(counts)
        low,high=np.quantile(np.asarray(draws)[finite],[.025,.975]) if allowed else (np.nan,np.nan)
        return dict(estimate=np.average(values,weights=weights),ci_low=low,ci_high=high,
                    n_pairs=len(h),n_subjects=h.subject.nunique())

    old_primary=[];old_balance=[];old_dose=[];old_placebo=[]
    for (arm,masker),g in pairs.groupby(['architecture','masker']):
        identity=dict(architecture=arm,masker=masker)
        e=g.loc[g.pair_eligible];x=g.loc[~g.pair_eligible]
        old_primary.append(dict(**identity,**independent_original_summary(e,'D')))
        old_dose.append(dict(**identity,scenario='dose_gap_at_most_5percent',endpoint='D',
                             **independent_original_summary(g.loc[g.dose_matched_pair],'D')))
        for variable in spec['diagnostic_features']:
            left=space['moments'](e,variable);right=space['moments'](x,variable)
            scale=np.sqrt((left[1]+right[1])/2)
            old_balance.append(dict(**identity,variable=variable,eligible_mean=left[0],excluded_mean=right[0],
                                    standardized_mean_difference=(left[0]-right[0])/scale if scale>0 else np.nan))
        for reference in ('circular_shift','permutation'):
            h=placebo.loc[placebo.architecture.eq(arm)&placebo.masker.eq(masker)
                          &placebo.reference.eq(reference)&placebo.joint_eligible]
            old_placebo.append(dict(**identity,reference=reference,**independent_original_summary(h,'G_real_minus_placebo')))
    with tempfile.TemporaryDirectory(prefix='selection-synthetic-') as directory:
        directory=Path(directory)
        fixture={'primary_mean_D_unadjusted.csv':pd.DataFrame(old_primary),
                 'eligible_excluded_characteristics.csv':pd.DataFrame(old_balance),
                 'secondary_mean_contrasts.csv':pd.DataFrame(old_dose),
                 'placebo_contrasts.csv':pd.DataFrame(old_placebo),
                 'swap_dose_per_background.csv':pd.DataFrame(dose_rows)}
        paths={name:directory/name for name in fixture}
        for name,frame in fixture.items():frame.to_csv(paths[name],index=False)
        space['DATA']['synthetic']=dict(pairs=pairs,placebo=placebo,subjects=subjects,paths=paths,
                                        bootstrap=sensitivity_counts,original_bootstrap=counts)
        with contextlib.redirect_stdout(io.StringIO()):
            diagnostic=space['replay_and_diagnostics']('synthetic')
            selection=space['selection_scenarios']('synthetic')
            dose=space['dose_diagnostics']('synthetic')
            reference=space['placebo_common_support']('synthetic')
        assert len(diagnostic['baseline_replay'])==4
        assert len(selection['tipping_points'])==8 and len(selection['normalized_bounds'])==4
        assert len(dose['dose_geometry_per_pair'])==len(pairs)
        assert not dose['dose_support_contrasts'].empty and not reference['common_support_placebo'].empty
        # Streamed geometry replay must fail if a dose point is silently duplicated.
        damaged=pd.concat([fixture['swap_dose_per_background.csv'],fixture['swap_dose_per_background.csv'].iloc[[0]]])
        damaged.to_csv(paths['swap_dose_per_background.csv'],index=False)
        try:
            with contextlib.redirect_stdout(io.StringIO()):space['dose_diagnostics']('synthetic')
        except space['AlignmentError'] as error:
            assert 'Duplicate pair/budget/background' in str(error)
        else:raise AssertionError('Duplicate intervention identity was accepted')
    print(f'Synthetic four-stage integration checks passed ({len(checks)} checks). Temporary fake CSVs removed.')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check-only',action='store_true',help='Validate cell syntax/schema without writing a notebook')
    parser.add_argument('--self-test',action='store_true',help='Run synthetic helper checks only; never study data')
    parser.add_argument('--rebuild-with-backup',action='store_true',
                        help='Archive exact prior notebook bytes before regenerating changed sources')
    args=parser.parse_args()
    if args.self_test:
        self_test()
    nb,spec_text=make_notebook()
    if args.check_only:
        print(f'Notebook syntax/schema validated: {len(nb.cells)} cells. No research cells executed.')
        return
    write_once(PLAN/'analysis_spec.json',spec_text)
    text=nbf.writes(nb)
    if NOTEBOOK.exists():
        existing=nbf.read(NOTEBOOK,as_version=4)
        if [c.source for c in existing.cells]!=[c.source for c in nb.cells]:
            if not args.rebuild_with_backup:
                raise FileExistsError('Existing notebook differs. Use a new version or explicit --rebuild-with-backup for a documented repair.')
            previous=NOTEBOOK.read_bytes()
            archive=PLAN/'repair_archive'/hashlib.sha256(previous).hexdigest()/NOTEBOOK.name
            archive.parent.mkdir(parents=True,exist_ok=True)
            if archive.exists():
                if archive.read_bytes()!=previous:raise RuntimeError('Notebook backup collision')
            else:archive.write_bytes(previous)
            temporary=NOTEBOOK.with_name(NOTEBOOK.name+'.builder.tmp')
            temporary.write_text(text)
            temporary.replace(NOTEBOOK)
            print('Previous notebook preserved:',archive)
            print('Regenerated:',NOTEBOOK)
        else:
            print('Existing notebook sources match; no notebook rewritten.')
    else:
        NOTEBOOK.write_text(text)
        print('Created:',NOTEBOOK)
    print('Only document generation was performed. The researcher runs the notebook.')


if __name__=='__main__':main()
