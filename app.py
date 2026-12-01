#!/usr/bin/env python3
from __future__ import annotations
import io, json, os
import pandas as pd
import streamlit as st
import screen as S
import optimize as O
import parameter_info as PI
HERE=os.path.dirname(os.path.abspath(__file__))
def rows(n): return S.read_csv(os.path.join(HERE,n))
def pick(xs,n): return dict(next(x for x in xs if x['name']==n))
def num(label,val,**kw):
    info=PI.PARAMETERS.get(label)
    if info:
        help_text=(f"{info.get('explanation','')}\n\nRecommended screening range: "
                   f"{info.get('low','not set')} to {info.get('high','not set')} {info.get('unit','')}. "
                   f"Status: {PI.STATUS[info['status']][0]}. Source/basis: {info.get('source','')}. "
                   f"Traceability: {info.get('citation','')}.")
        kw.setdefault('help', help_text)
    value=st.number_input(label,value=float(val),**kw)
    if info and isinstance(value,(int,float)):
        lo,hi=info.get('low'),info.get('high')
        if lo is not None and hi is not None and not (float(lo) <= float(value) <= float(hi)):
            st.caption(f"⚠ Outside the recommended screening range {lo:g}–{hi:g} {info.get('unit','')}. The model will run, but sensitivity or calibration is required.")
    return value
def parse(s): return [float(x.strip()) for x in s.split(',') if x.strip()]
def json_bytes(x): return json.dumps(x,indent=2).encode()
def csv_bytes(x): return pd.DataFrame([x]).to_csv(index=False).encode()

def validate(mon,tpl,ini,pr):
    errs=[]
    if not 0<tpl['porosity']<1: errs.append('Porosity must be between 0 and 1.')
    if pr['P_vac_kpa']<=0 or pr['P_amb_kpa']<=0: errs.append('Absolute pressures must be positive.')
    if not 0<=pr['initial_acetone_vol_fraction']<=1: errs.append('Initial acetone fraction must be 0–1.')
    if not 0<=pr['phi_surf_cure']<=1: errs.append('Cure surface acetone fraction must be 0–1.')
    if ini['f']<0 or ini['f']>1: errs.append('Initiator efficiency f must be 0–1.')
    return errs

st.set_page_config(page_title='Bubble-risk process explorer',layout='wide')
st.title('Bubble-risk process explorer')
st.caption('Revised screening interface: measured inputs, boundary conditions, calibration parameters and numerical settings are separated.')
mons,inis,tpls=rows('monomers.csv'),rows('initiators.csv'),rows('templates_example.csv')
cfg=json.load(open(os.path.join(HERE,'screen_config.json'))); base=cfg['process']
with st.sidebar:
    st.header('Presets')
    mn=st.selectbox('Formulation preset',[x['name'] for x in mons])
    inn=st.selectbox('Initiator preset',[x['name'] for x in inis],index=[x['name'] for x in inis].index('BPO'))
    tn=st.selectbox('Wood preset',[x['name'] for x in tpls])
    uploaded=st.file_uploader('Load case JSON',type='json')
    st.warning('“No bubbling predicted” means R never exceeds 1 in this screening model. It is not proof of zero bubbles.')
mon,ini,tpl=pick(mons,mn),pick(inis,inn),pick(tpls,tn)
loaded={}
if uploaded:
    try: loaded=json.load(uploaded)
    except Exception as e: st.sidebar.error(f'Invalid JSON: {e}')

def L(section,key,default): return loaded.get(section,{}).get(key,default)

t1,t2,t3,t4,t5=st.tabs(['Inputs','Check one process','Find shortest process','Parameter sources','Case and model scope'])
with t1:
    a,b,c=st.columns(3)
    with a:
        st.subheader('Measured formulation inputs')
        mon['name']=st.text_input('Formulation name',L('formulation','name',mon['name']))
        mon['M_g_mol']=num('Effective molar mass (g/mol)',L('formulation','M_g_mol',mon['M_g_mol']),min_value=1e-6)
        mon['rho_g_mL']=num('Density (g/mL)',L('formulation','rho_g_mL',mon['rho_g_mL']),min_value=1e-6)
        mon['D_free_m2_s']=num('Acetone-formulation mutual diffusivity (m²/s)',L('formulation','D_free_m2_s',mon['D_free_m2_s']),min_value=1e-14,format='%.3e')
        mon['dHp_kJ_mol']=num('Polymerisation heat (kJ/mol)',L('formulation','dHp_kJ_mol',mon['dHp_kJ_mol']),min_value=0.)
        mon['cp_J_g_K']=num('Heat capacity (J/g/K)',L('formulation','cp_J_g_K',mon['cp_J_g_K']),min_value=1e-6)
        st.subheader('Initiator formulation')
        basis=st.selectbox('Loading basis',['wt% active initiator / monomer','wt% commercial product / monomer'],index=0)
        active_fraction=num('Active fraction of initiator product',L('initiator','active_fraction',1.0),min_value=0.001,max_value=1.0)
    with b:
        st.subheader('Wood and specimen')
        tpl['name']=st.text_input('Wood/sample name',L('wood','name',tpl['name']))
        tpl['thickness_mm']=num('Thickness (mm)',L('wood','thickness_mm',tpl['thickness_mm']),min_value=.01)
        tpl['length_mm']=num('Length along grain (mm)',L('wood','length_mm',tpl['length_mm']),min_value=.01)
        width_mm=num('Width (mm; metadata only)',L('wood','width_mm',10.0),min_value=.01)
        tpl['porosity']=num('Accessible porosity',L('wood','porosity',tpl['porosity']),min_value=.001,max_value=.999)
        tpl['K_L_m2']=num('K along grain (m²)',L('wood','K_L_m2',tpl['K_L_m2']),min_value=1e-22,format='%.3e')
        tpl['K_T_m2']=num('K through thickness (m²)',L('wood','K_T_m2',tpl['K_T_m2']),min_value=1e-22,format='%.3e')
        tpl['r_L_um']=num('Pore radius along grain (µm)',L('wood','r_L_um',tpl['r_L_um']),min_value=1e-5)
        tpl['r_T_um']=num('Pore radius through thickness (µm)',L('wood','r_T_um',tpl['r_T_um']),min_value=1e-5)
        tpl['solid_rho_g_cm3']=num('Wood solid density (g/cm³)',L('wood','solid_rho_g_cm3',tpl.get('solid_rho_g_cm3',1.5) or 1.5),min_value=.1)
        tpl['solid_cp_J_g_K']=num('Wood solid heat capacity (J/g/K)',L('wood','solid_cp_J_g_K',tpl.get('solid_cp_J_g_K',1.7) or 1.7),min_value=.1)
    with c:
        st.subheader('Initial state and boundaries')
        initial_phi=num('Initial acetone fraction in pore liquid',L('process','initial_acetone_vol_fraction',1.0),min_value=0.,max_value=1.)
        Pvac=num('Infiltration pressure (kPa absolute)',L('process','P_vac_kpa',5.0),min_value=.01)
        Tinf=num('Infiltration temperature (°C)',L('process','T_inf_c',base['T_inf_c']))
        cure_pressure=num('Cure pressure (kPa absolute)',L('process','P_amb_kpa',base['P_amb_kpa']),min_value=.01)
        boundary=st.selectbox('Cure solvent boundary',['Ideal sink','Fixed surface acetone fraction','Sealed'],index=['Ideal sink','Fixed surface acetone fraction','Sealed'].index(L('process','boundary','Sealed')) if L('process','boundary','Sealed') in ['Ideal sink','Fixed surface acetone fraction','Sealed'] else 2)
        phi_surface=num('Surface acetone fraction during cure',L('process','phi_surf_cure',base['phi_surf_cure']),min_value=0.,max_value=1.,disabled=boundary!='Fixed surface acetone fraction')
        p_air=num('Initial dissolved-gas equivalent pressure (kPa)',L('process','p_air0_kpa',base['p_air0_kpa']),min_value=0.)
        gas_surface=num('Surface gas-equilibrium pressure (kPa)',L('process','gas_surface_kpa',base['gas_surface_kpa']),min_value=0.)
        tpl['tau_h_s']=num('Thermal response time constant (s)',L('process','tau_h_s',tpl.get('tau_h_s',60.0) or 60.0),min_value=.1)

    with st.expander('Kinetics and calibration parameters'):
        x,y,z=st.columns(3)
        with x:
            mon['Kpt70']=num('kp/sqrt(kt) at 70 °C',L('formulation','Kpt70',mon['Kpt70']),min_value=0.)
            mon['E_pt_kJ_mol']=num('Activation energy for kp/sqrt(kt) (kJ/mol)',L('formulation','E_pt_kJ_mol',mon['E_pt_kJ_mol']),min_value=0.)
            mon['A_g']=num('Gel-effect factor',L('calibration','A_g',mon['A_g']),min_value=0.)
            mon['S_gas_mol_L_kPa']=num('Base gas solubility (mol/L/kPa)',L('calibration','S_gas_mol_L_kPa',mon['S_gas_mol_L_kPa']),min_value=1e-12,format='%.3e')
        with y:
            ini['lnA']=num('ln(A)',L('initiator','lnA',ini['lnA']))
            ini['Ea_kJ_mol']=num('Initiator decomposition Ea (kJ/mol)',L('initiator','Ea_kJ_mol',ini['Ea_kJ_mol']),min_value=0.)
            ini['f']=num('Initiator efficiency',L('initiator','f',ini['f']),min_value=0.,max_value=1.)
            ini['gas_yield']=num('Effective gas yield (mol/mol)',L('calibration','gas_yield',ini['gas_yield']),min_value=0.)
            ini['gas_S_factor']=num('Gas-solubility multiplier',L('calibration','gas_S_factor',ini.get('gas_S_factor',1.0)),min_value=1e-6)
        with z:
            gamma=num('Acetone activity coefficient',L('calibration','gamma',base['gamma']),min_value=.01)
            ED_kJ=num('Diffusion activation energy (kJ/mol)',L('calibration','E_D_kJ_mol',base['E_D_J_mol']/1000),min_value=0.)
            bD=num('Cure diffusivity reduction b_D',L('calibration','b_D',base['b_D']),min_value=0.)
            gas_D=num('Gas/acetone diffusivity ratio',L('calibration','gas_D_factor',base['gas_D_factor']),min_value=.001)
            gas_b=num('Gas conversion-dependence fraction',L('calibration','gas_b_fraction',base['gas_b_fraction']),min_value=0.)
            alpha_trap=num('Conversion marking trapped bubbles',L('calibration','alpha_trap',base['alpha_trap']),min_value=0.,max_value=1.)
    with st.expander('Advanced numerical settings'):
        Nx=st.number_input('Grid cells along grain',4,100,int(L('numerics','Nx',cfg['grid']['Nx'])))
        Nz=st.number_input('Grid cells through thickness',4,60,int(L('numerics','Nz',cfg['grid']['Nz'])))
        dt_hold=num('Maximum hold time step (s)',L('numerics','dt_hold_s',120.),min_value=.1)

grid={'Nx':int(Nx),'Nz':int(Nz)}
pr=dict(base); pr.update(P_vac_kpa=Pvac,T_inf_c=Tinf,P_amb_kpa=cure_pressure,initial_acetone_vol_fraction=initial_phi,
 gamma=gamma,sealed=boundary=='Sealed',phi_surf_cure=0.0 if boundary=='Ideal sink' else phi_surface,p_air0_kpa=p_air,
 gas_surface_kpa=gas_surface,E_D_J_mol=ED_kJ*1000,b_D=bD,gas_D_factor=gas_D,gas_b_fraction=gas_b,
 alpha_trap=alpha_trap,dt_hold_s=dt_hold)
case={'schema_version':'2.0','formulation':mon,'initiator':{**ini,'active_fraction':active_fraction,'loading_basis':basis},
 'wood':{**tpl,'width_mm':width_mm},'process':{**pr,'boundary':boundary},'calibration':{'A_g':mon['A_g'],'S_gas_mol_L_kPa':mon['S_gas_mol_L_kPa'],'gas_yield':ini['gas_yield'],'gas_S_factor':ini['gas_S_factor'],'gamma':gamma,'E_D_kJ_mol':ED_kJ,'b_D':bD,'gas_D_factor':gas_D,'gas_b_fraction':gas_b,'alpha_trap':alpha_trap},'numerics':{**grid,'dt_hold_s':dt_hold}}
errs=validate(mon,tpl,ini,pr)
if errs: st.error(' '.join(errs))
with t2:
    st.subheader('Evaluate one process')
    c1,c2,c3=st.columns(3)
    with c1: inf_h=num('Infiltration time (h)',4.,min_value=.01); product_loading=num('Initiator product loading (wt%)',0.3,min_value=.001)
    with c2: Tc=num('Cure temperature (°C)',72.5); ramp=num('Heating rate (°C/min)',1.5,min_value=.01)
    with c3: preT=num('Pre-hold temperature (°C)',45.); premin=num('Pre-hold time (min)',0.,min_value=0.); maxh=num('Maximum cure time (h)',12.,min_value=.1); adone=num('Target conversion',.95,min_value=.01,max_value=.999)
    if st.button('Check process',type='primary',disabled=bool(errs)):
        active_loading=product_loading*active_fraction; pr['t_max_hours']=inf_h
        g=S.geometry(tpl,mon,grid); snaps,_,floor=S.infiltrate(g,pr,[inf_h],None,initial_phi)
        sched=O.schedule_str(Tinf,Tc,ramp,[preT,premin],maxh); r=S.cure(tpl,mon,ini,g,pr,snaps[inf_h],active_loading,sched,alpha_stop=adone)
        ok=r['first'] is None
        (st.success if ok else st.error)('No bubbling predicted.' if ok else 'Bubbling predicted.')
        out={'no_bubbling_predicted':ok,'peak_R':r['peak_R'],'infiltration_h':inf_h,'active_initiator_wt_pct':active_loading,'cure_h':None if r['t_done'] is None else r['t_done']/3600,'total_h':None if r['t_done'] is None else inf_h+r['t_done']/3600,'centre_acetone_after_infiltration_pct':100*snaps[inf_h][-1,-1],'floor_pct':100*floor,'T_peak_c':r['T_peak'],'alpha_end':r['alpha']}
        st.dataframe(pd.DataFrame([out]),use_container_width=True); st.download_button('Download result CSV',csv_bytes(out),'process_result.csv','text/csv')
with t3:
    st.subheader('Find shortest process with no bubbling predicted')
    d1,d2=st.columns(2)
    with d1: ihs=st.text_input('Infiltration times (h)','0.25,0.5,1,2,3,4,6,8,12,16,24'); Ts=st.text_input('Cure temperatures (°C)','50,55,60,65,70,75,80'); products=st.text_input('Initiator product loadings (wt%)','0.1,0.2,0.3,0.5,1.0')
    with d2: ph=st.text_input('Pre-holds temperature:minutes','0:0,45:60,45:120'); gel_lim=num('Maximum centre acetone at gel (vol%)',15.,min_value=0.,max_value=100.); target=num('Target conversion ',.95,min_value=.01,max_value=.999); maxopt=num('Maximum cure time (h) ',12.,min_value=.1); ropt=num('Heating rate (°C/min) ',1.5,min_value=.01)
    if st.button('Run process search',type='primary',disabled=bool(errs)):
        try:
            h=sorted(set(parse(ihs))); t=parse(Ts); w=[v*active_fraction for v in parse(products)]; pre=[[float(z) for z in v.split(':')] for v in ph.split(',') if v.strip()]
            combinations=len(t)*len(w)*len(pre); st.info(f'{combinations} cure settings; {len(h)} infiltration times.')
            po=dict(pr); po['t_max_hours']=max(h); opt={'alpha_done':target,'inf_hours_grid':h,'cure_T_c':t,'initiator_wt_pct':w,'prehold':pre,'ramp_c_per_min':ropt,'max_cure_hours':maxopt,'dt_hold_s':dt_hold,'max_acetone_at_gel_vol_pct':gel_lim}
            g=S.geometry(tpl,mon,grid); snaps,_,floor=S.infiltrate(g,po,h,None,initial_phi); best,nset,nok=O.best_for_initiator(tpl,mon,ini,g,po,opt,snaps,h)
            if best is None: st.error('No feasible process found in this search space.')
            else:
                st.success(f"Shortest predicted bubble-free process: {best['total_h']:.2f} h")
                best['product_loading_wt_pct']=best['wt_pct']/active_fraction; best['active_fraction']=active_fraction; best['P_cure_kpa_abs']=cure_pressure
                st.dataframe(pd.DataFrame([best]),use_container_width=True); st.download_button('Download suggestion CSV',csv_bytes(best),'process_suggestion.csv','text/csv')
        except Exception as e: st.exception(e)
with t4:
    st.subheader('Parameter defaults, limits and evidence status')
    st.caption('The ranges below are recommended screening ranges, not universal physical bounds. Values outside them are allowed but are flagged in the input tab.')
    legend='  '.join([f"**{label}**" for label,_ in PI.STATUS.values()])
    st.markdown(legend)
    source_df=pd.DataFrame(PI.table_rows())
    groups=['All']+list(dict.fromkeys(source_df['Group']))
    selected_group=st.selectbox('Parameter group',groups)
    shown=source_df if selected_group=='All' else source_df[source_df['Group']==selected_group]
    st.dataframe(shown,use_container_width=True,hide_index=True,column_config={
        'Why it matters': st.column_config.TextColumn(width='large'),
        'Source / basis': st.column_config.TextColumn(width='large'),
        'Citation / traceability': st.column_config.TextColumn(width='large')})
    st.download_button('Download parameter source table CSV',shown.to_csv(index=False).encode(),'parameter_source_table.csv','text/csv')
    with st.expander('How to interpret the limits and status labels',expanded=True):
        st.markdown("""- **Literature / experimental**: a direct property or project process value. It may still depend on temperature, purity or formulation.
- **Literature-informed**: a defensible starting value or range, but not measured for this exact wood-HEMA-acetone system.
- **Model estimate**: physically motivated assumption. Use a sensitivity range and do not report the default as a measured property.
- **Calibration required**: a closure parameter that should be fitted to experiments before defining operating limits.
- **Process / numerical choice**: specimen, boundary, schedule or resolution setting selected by the user.

The app keeps values outside recommended ranges usable because research screening may intentionally explore them. It displays a warning instead of silently clipping the value.""")
with t5:
    st.subheader('Reproducible case file')
    st.download_button('Download case JSON',json_bytes(case),'bubble_risk_case.json','application/json')
    g=S.geometry(tpl,mon,grid); st.json({'derived':{'D_L_m2_s':g['DL0'],'D_T_m2_s':g['DT0'],'tau_L':g['tauL'],'tau_T':g['tauT'],'warnings':g['warns']}})
    st.markdown('''### Scope
- Permeability is used to infer tortuosity and effective diffusivity; Darcy flow is not modelled.
- Width is stored for traceability but is not used by the present 2D normalized model.
- Surface tension, nucleation barriers, bubble growth, finite-bath effects and local thermal gradients are not modelled.
- BPO effective gas yield and gas-solubility multiplier remain calibration placeholders.
- Use experimental calibration before defining operating limits.''')
