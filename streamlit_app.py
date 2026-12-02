"""MUSTEM–MSILUM research dashboard. Run: streamlit run streamlit_app.py"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from pathlib import Path

from mslim_budget_scenarios import (
    ALPHA, BASE_YEAR, CSV_NAME, DISCOUNT_RATE, INITIAL_2023 as INITIAL,
    P_REPORTED as P, ROAD_ESAL as ESAL, ROAD_LENGTH_KM as LENGTH,
    SCENARIOS, T, UGX_PER_USD, normalized_transition, run_budget_scenarios, unit_costs,
)

st.set_page_config(page_title=' Road Pavement Deterioration | Uganda', page_icon='🛣️', layout='wide', initial_sidebar_state='expanded')
ROOT = Path(__file__).resolve().parent
STATES=['Good','Fair','Poor','Bad']
COLORS={'Good':'#15803d','Fair':'#b77900','Poor':'#c45b12','Bad':'#c62828'}
ROADS={'A006':'Kawempe–Luweero–Kafu','A002':'Kibuye–Mpigi–Lukaya–Masaka','A001':'Lugazi–Jinja–Malaba'}

st.markdown('''<style>
:root {color-scheme:light;}
.stApp, [data-testid="stAppViewContainer"] {background:#f7f9fc;color:#17243b;}
[data-testid="stSidebar"], [data-testid="stSidebarContent"] {background:#edf3fb;color:#17243b;}
[data-testid="stHeader"] {background:#f7f9fc;}
[data-testid="stMetric"] {background:#ffffff;border:1px solid #d7e2f0;padding:18px;border-radius:14px;box-shadow:0 2px 7px rgba(21,47,83,.05);}
[data-testid="stMetricLabel"], [data-testid="stMetricValue"], [data-testid="stMetricDelta"] {color:#14243b;}
.stApp p,.stApp label,.stApp li,.stApp span,.stApp h1,.stApp h2,.stApp h3,.stApp h4 {color:#17243b;}
.stApp [data-testid="stWidgetLabel"] p {font-weight:600;color:#17243b;}
.stApp [data-baseweb="select"] > div, .stApp [data-baseweb="input"] > div {background:#ffffff;color:#14243b;border-color:#b9c9de;}
.stApp [data-baseweb="select"] span {color:#14243b;}
.stApp [data-testid="stDataFrame"] {background:#ffffff;}
.stApp [data-testid="stTabs"] button {color:#253b5a;font-weight:650;}
.stApp [data-testid="stTabs"] button[aria-selected="true"] {color:#1356b5;}
.stButton button, .stDownloadButton button {border-radius:9px;font-weight:650;}
h1,h2,h3 {letter-spacing:-.025em;}
.block-container {padding-top:1.4rem;max-width:1550px;}
.hero {background:linear-gradient(115deg,#e7f1ff,#ffffff 65%,#e9f7f5);border:1px solid #cbdcf0;padding:25px 30px;border-radius:18px;margin-bottom:22px;}
.hero h1{font-size:2.2rem;margin:0 0 8px;color:#102d53!important}.hero p{color:#365472!important;margin:0;font-size:1.02rem;}
.smallnote {color:#4b627d;font-size:.9rem;}
</style>''',unsafe_allow_html=True)

@st.cache_data
def baseline():
    rows=[]
    for road in ROADS:
        p = normalized_transition(road)
        n=np.asarray(INITIAL[road],dtype=float)
        for year in range(BASE_YEAR, BASE_YEAR + T + 1):
            rows.append({'Road':road,'Year':year,**dict(zip(STATES,n)), 'Good + Fair':n[0]+n[1], 'Total':n.sum()})
            n=n@p
    return pd.DataFrame(rows)

@st.cache_data
def budget_results():
    return run_budget_scenarios()


@st.cache_data
def optimized():
    path=ROOT/'mslim_unlimited_annual.csv'
    if not path.exists():return pd.DataFrame()
    df=pd.read_csv(path).rename(columns={'road':'Road','year':'Year','good':'Good','fair':'Fair','poor':'Poor','bad':'Bad','annual_cost_usd_000':'Cost (USD 000)','patched_segment_equivalents':'Patched','overlaid_segment_equivalents':'Overlaid'})
    df['Good + Fair']=df['Good']+df['Fair']
    df['Total']=df[STATES].sum(axis=1)
    return df

def money(v):return f'${v/1000:,.2f}M' if abs(v)>=1000 else f'${v:,.1f}k'
def plot_style(fig,height=420):
    fig.update_layout(height=height,template='plotly_white',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',font=dict(color='#17243b',size=14),margin=dict(l=10,r=15,t=48,b=10),legend=dict(orientation='h',y=1.13,x=0),hovermode='x unified')
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor='rgba(80,110,150,.17)')
    return fig

st.sidebar.markdown('## 🛣️ Pavement Intelligence')
st.sidebar.caption('MUSTEM · MSILUM | Research decision support')
selected=st.sidebar.multiselect('Road corridors',list(ROADS),default=list(ROADS),format_func=lambda r:f'{r} · {ROADS[r]}')
if not selected:st.warning('Select at least one corridor.');st.stop()
end_year=st.sidebar.slider('Projection year', BASE_YEAR, BASE_YEAR + T, BASE_YEAR + T)
unit=st.sidebar.radio('Display condition as',['Percentage (%)','Expected segments'],horizontal=False)
percent=unit.startswith('Percentage')
st.sidebar.divider()
st.sidebar.caption('2023 baseline · annual Markov transition · no-maintenance benchmark')

st.markdown('<div class="hero"><h1>Uganda Road Pavement Intelligence</h1><p>Integrated pavement deterioration forecasting and maintenance-cost exploration · 2023–2033</p></div>',unsafe_allow_html=True)
base=baseline(); focus=base[(base.Road.isin(selected)) & (base.Year<=end_year)].copy()
current=focus[focus.Year==end_year]; first=focus[focus.Year==2023]
tot=current['Total'].sum(); goodfair=current['Good + Fair'].sum()/tot*100; bad=current.Bad.sum()/tot*100
c1,c2,c3,c4=st.columns(4)
c1.metric('Corridors',len(selected));c2.metric('Studied length',f'{sum(LENGTH[r] for r in selected):,.0f} km');c3.metric('Good + Fair',f'{goodfair:.1f}%',delta=f'{goodfair-first["Good + Fair"].sum()/first.Total.sum()*100:+.1f} pp')
c4.metric('Bad condition',f'{bad:.1f}%',delta=f'{bad-first.Bad.sum()/first.Total.sum()*100:+.1f} pp',delta_color='inverse')

baseline_tab,budget_tab,compare_tab,cost_tab,model_tab,downloads_tab=st.tabs(['📉 Deterioration','Budget scenarios','🔀 Maintenance comparison','💰 Costs & interventions','🧪 Model audit','📥 Data export'])
with baseline_tab:
    st.subheader('Do-Nothing · all four pavement states')
    r=st.selectbox('View a corridor or the selected network',['Selected network']+selected,format_func=lambda x:x if x=='Selected network' else f'{x} — {ROADS[x]}')
    subset=focus if r=='Selected network' else focus[focus.Road==r]
    chartdf=subset.groupby('Year',as_index=False)[STATES].sum()
    if percent:chartdf[STATES]=chartdf[STATES].div(chartdf[STATES].sum(axis=1),axis=0)*100
    long=chartdf.melt('Year',var_name='Condition',value_name='Value')
    a,b=st.columns([1.4,1])
    with a:
        fig=px.line(long,x='Year',y='Value',color='Condition',color_discrete_map=COLORS,markers=True,category_orders={'Condition':STATES},title='Annual deterioration trajectory')
        fig.update_yaxes(title='Share (%)' if percent else 'Expected segments');st.plotly_chart(plot_style(fig),use_container_width=True)
    with b:
        fig=px.area(long,x='Year',y='Value',color='Condition',color_discrete_map=COLORS,category_orders={'Condition':STATES},title='Pavement condition composition')
        fig.update_yaxes(title='Share (%)' if percent else 'Expected segments');st.plotly_chart(plot_style(fig),use_container_width=True)
    st.markdown('#### Corridor-by-corridor deterioration')
    cols=st.columns(len(selected))
    for col,road in zip(cols,selected):
        with col:
            rd=focus[focus.Road==road].copy()
            if percent:rd[STATES]=rd[STATES].div(rd.Total,axis=0)*100
            fig=px.area(rd.melt('Year',value_vars=STATES,var_name='Condition',value_name='Value'),x='Year',y='Value',color='Condition',color_discrete_map=COLORS,category_orders={'Condition':STATES},title=road)
            st.plotly_chart(plot_style(fig,280),use_container_width=True)
    st.dataframe(chartdf.style.format({s:'{:,.2f}' for s in STATES}),hide_index=True,use_container_width=True)

with budget_tab:
    st.subheader('Budget-constrained maintenance')
    st.caption(
        'Corridor caps are allocated by length. The cap per segment is a corridor average. '
        'Treatment quantities are expected segment equivalents and can include repeat treatment.'
    )
    scenario_order = ['Do-Nothing', *SCENARIOS]
    budget_data = budget_results()
    visible = budget_data[
        budget_data['Corridor'].isin(selected) & (budget_data['Year'] <= end_year)
    ]
    good_fair = 'Good + Fair percent'
    serviceability = {
        'Good or Fair (%)': good_fair,
        'Bad (%)': 'Bad percent',
    }
    metric = st.selectbox('Condition measure', list(serviceability))
    fig = px.line(
        visible, x='Year', y=serviceability[metric], color='Scenario',
        facet_col='Corridor', facet_col_wrap=2, markers=True,
        category_orders={'Scenario': scenario_order, 'Corridor': selected},
        color_discrete_map=dict(zip(scenario_order, ['#64748b', '#15803d', '#1767b2', '#c45b12'])),
        labels={serviceability[metric]: metric},
    )
    fig.update_yaxes(range=[0, 100])
    if metric == 'Good or Fair (%)':
        fig.add_hline(y=100 * ALPHA, line_dash='dash', line_color='#b77900')
    st.plotly_chart(plot_style(fig, 570 if len(selected) > 2 else 390), use_container_width=True)

    annual_columns = [
        'Annual cap UGX', 'Annual cap UGX per modeled segment', 'Spend UGX', 'Unspent UGX',
        'Patched segment equivalents', 'Overlaid segment equivalents',
    ]
    condition_percent_columns = [good_fair, 'Bad percent', 'Shortfall below 80 percent (pp)']
    currency_format = {column: '{:,.0f}' for column in annual_columns[:4]}

    st.markdown(f'#### {end_year} comparison by corridor')
    st.caption(
        'Annual cap is available funding. Spend is modeled intervention cost and unspent is the '
        'difference. The per-segment cap divides the corridor cap by the modeled segment count. '
        'Good or Fair and Bad are shares after treatment. The shortfall is measured in percentage '
        'points below 80%.'
    )
    summary = visible[visible['Year'] == end_year]
    st.dataframe(
        summary[['Corridor', 'Scenario', *annual_columns, *condition_percent_columns]]
        .style.format('{:,.2f}').format(currency_format),
        hide_index=True, use_container_width=True,
    )

    with st.expander('Annual treatment and condition details', expanded=True):
        scenario = st.selectbox('Funding scenario', list(SCENARIOS))
        detail = visible[visible['Scenario'] == scenario]
        economic_columns = [
            'Patching cost UGX per treated segment', 'Overlay cost UGX per treated segment',
            'Discounted spend UGX (2023 base)',
        ]
        condition_columns = []
        for state in STATES:
            column = f'{state} (%)' if percent else state
            if percent:
                detail = detail.assign(**{column: 100 * detail[state] / detail['Segment count']})
            condition_columns.append(column)
        st.dataframe(
            detail[['Corridor', 'Year', 'Segment count', 'Mean segment length km',
                    *annual_columns, *economic_columns, *condition_columns, *condition_percent_columns]]
            .style.format('{:,.2f}').format({
                **currency_format, **{column: '{:,.0f}' for column in economic_columns},
                'Segment count': '{:,.0f}', 'Mean segment length km': '{:.3f}',
            }),
            hide_index=True, use_container_width=True,
        )
    st.caption(
        '2023 is the observed baseline. From 2024, the table reports condition after annual treatment. '
        'The dashed line marks the 80% Good or Fair target. Treatment costs use UGX 3,700 per USD.'
    )

with compare_tab:
    st.subheader('Do-Nothing versus exploratory unlimited-funding policy')
    opt=optimized()
    ##st.info('The maintenance solution is a continuous expected-segment LP, not the thesis’s integer MSILUM. It additionally permits Bad → Good overlay. It is a sensitivity case, not a thesis-validated optimum.')
    if opt.empty:st.error('The file mslim_unlimited_annual.csv is missing from the project folder.')
    else:
        cmp=base[base.Road.isin(selected)].copy(); cmp['Scenario']='Do-Nothing'
        o=opt[opt.Road.isin(selected)].copy();o['Scenario']='Exploratory unlimited funding'
        combo=pd.concat([cmp,o],ignore_index=True)
        combo=combo[combo.Year<=end_year]
        aggregate=combo.groupby(['Year','Scenario'],as_index=False)[STATES].sum()
        aggregate['Good + Fair (%)']=100*(aggregate.Good+aggregate.Fair)/aggregate[STATES].sum(axis=1)
        fig=px.line(aggregate,x='Year',y='Good + Fair (%)',color='Scenario',markers=True,title='Network serviceability: Good + Fair',color_discrete_sequence=['#c62828','#087e78'])
        fig.add_hline(y=80,line_dash='dash',line_color='#b77900',annotation_text='80% target')
        st.plotly_chart(plot_style(fig,440),use_container_width=True)
        st.caption('2023 is the common observed baseline; interventions begin in 2024. Maintenance condition is measured after annual treatment, before subsequent deterioration.')
        a,b=st.columns(2)
        for col,scenario in zip((a,b),('Do-Nothing','Exploratory unlimited funding')):
            with col:
                tmp=aggregate[aggregate.Scenario==scenario].melt('Year',value_vars=STATES,var_name='Condition',value_name='Segments')
                fig=px.area(tmp,x='Year',y='Segments',color='Condition',color_discrete_map=COLORS,category_orders={'Condition':STATES},title=scenario)
                st.plotly_chart(plot_style(fig,350),use_container_width=True)
with cost_tab:
    st.subheader('Maintenance costs & treatment requirements')
    st.caption('Treatment unit costs from Table 3-7, USD thousands per km; interpolation by ESAL and 10% discount rate are assumptions in the Python model.')
    costrows=[]
    for road in selected:
        patch, overlay = unit_costs(ESAL[road])
        costrows.append({'Road':road,'Length (km)':LENGTH[road],'ESAL':ESAL[road],'Patching (USD 000/km)':patch,'Overlay (USD 000/km)':overlay})
    st.dataframe(pd.DataFrame(costrows).style.format({'Patching (USD 000/km)':'{:,.2f}','Overlay (USD 000/km)':'{:,.2f}'}),hide_index=True,use_container_width=True)
    legacy = optimized()
    unlimited = 'Exploratory unlimited funding'
    selection = st.selectbox(
        'Cost and intervention scenario',
        [*SCENARIOS, 'Do-Nothing'] + ([unlimited] if not legacy.empty else []),
        index=1,
    )
    spend, cap, pv = 'Spend (UGX m)', 'Annual cap (UGX m)', 'Present value (UGX m)'
    if selection == unlimited:
        costs = legacy.loc[legacy.Road.isin(selected) & (legacy.Year <= end_year)].copy()
        costs[spend] = costs['Cost (USD 000)'] * UGX_PER_USD / 1000
        costs[pv] = costs[spend] / (1 + DISCOUNT_RATE) ** (costs.Year - BASE_YEAR)
        st.caption('This exploratory series uses the earlier treatment rule allowing Bad → Good overlay.')
    else:
        data = budget_results()
        costs = data.loc[
            data.Corridor.isin(selected) & (data.Scenario == selection)
            & data.Year.between(BASE_YEAR + 1, end_year)
        ].rename(columns={
            'Corridor': 'Road', 'Patched segment equivalents': 'Patched',
            'Overlaid segment equivalents': 'Overlaid',
        }).copy()
        for source, destination in [
            ('Spend UGX', spend), ('Annual cap UGX', cap),
            ('Discounted spend UGX (2023 base)', pv),
        ]:
            costs[destination] = costs[source] / 1e6

    if costs.empty:
        st.info('Select a projection year from 2024 onward to see annual maintenance results.')
    else:
        first, second, third = st.columns(3)
        first.metric('Cumulative modeled spend', f"UGX {costs[spend].sum():,.2f}m")
        second.metric('Present value at 10%', f"UGX {costs[pv].sum():,.2f}m")
        third.metric('Overlay segment equivalents', f"{costs.Overlaid.sum():,.1f}")
        fig = px.bar(
            costs, x='Year', y=spend, color='Road', barmode='stack',
            title='Annual expenditure by corridor',
            color_discrete_sequence=['#1767b2','#7c3fb3','#15803d'],
        )
        if cap in costs:
            annual_caps = costs.groupby('Year', as_index=False)[cap].sum()
            fig.add_scatter(x=annual_caps.Year, y=annual_caps[cap], name='Annual cap',
                            mode='lines+markers', line=dict(color='#a15c00', dash='dash'))
        st.plotly_chart(plot_style(fig), use_container_width=True)
        left, right = st.columns(2)
        with left:
            shares = costs.groupby('Road', as_index=False)[spend].sum()
            if shares[spend].sum() > 0:
                fig = px.pie(shares, names='Road', values=spend, hole=.62,
                             title='Share of maintenance spending')
                st.plotly_chart(plot_style(fig,360), use_container_width=True)
            else:
                st.info('All selected corridors have zero modeled maintenance spending.')
        with right:
            treatments = costs.groupby('Year', as_index=False)[['Patched','Overlaid']].sum()
            treatments = treatments.melt('Year', var_name='Treatment', value_name='Segment equivalents')
            fig = px.bar(treatments, x='Year', y='Segment equivalents', color='Treatment',
                         barmode='stack', title='Annual intervention demand',
                         color_discrete_sequence=['#1767b2','#bd7000'])
            st.plotly_chart(plot_style(fig,360), use_container_width=True)
        columns = ['Road', 'Year', 'Patched', 'Overlaid', spend, pv]
        if cap in costs:
            columns.insert(4, cap)
        st.dataframe(costs[columns].round(3), hide_index=True, use_container_width=True)
    st.caption(
        'Spending is modeled in UGX. The annual cap applies to undiscounted spending. '
        'Present value discounts each year to 2023. Treatment quantities are expected segment equivalents.'
    )
with model_tab:
    st.subheader('Thesis-to-code consistency review')
    st.markdown('#### Proposed treatment framework and modeled effects')
    st.table(pd.DataFrame([
        ('Good (1)', 'Routine or preventive maintenance', 'Good remains Good immediately'),
        ('Fair (2)', 'Preventive or periodic surface treatment', 'Patching or overlay → Good'),
        ('Poor (3)', 'Structural overlay or strengthening', 'Patching → Fair; overlay → Good'),
        ('Bad (4)', 'Major rehabilitation or reconstruction', 'Bad remains Bad in the budget model'),
    ], columns=['Starting state', 'Table 3-6 intervention', 'Budget model transition']))
    st.caption('Do-Nothing preserves the starting state immediately, followed by annual Markov deterioration.')
    st.latex(r'C^{\mathrm{actual}}_{ikt}=C_{ikt}x_{ikt},\qquad C^{\mathrm{PV}}_{ikt}=\rho_t C_{ikt}x_{ikt}')
    st.latex(r's^{t}_{it}=\max(1,s_{it}-x_{i1t}-2x_{i2t})')
    st.latex(r'\rho_t=(1+0.10)^{-t},\qquad \sum_{i,k}C_{ikt}x_{ikt}\le B_t')
    st.caption(
        'The code applies the equations to continuous condition-group quantities. Each quantity '
        'follows one treatment route. The objective includes discounted treatment cost plus a '
        'penalty for missing the serviceability target.'
    )
    checks=[
        ('IRI classes','Good 0–3.50; Fair 3.51–5.00; Poor 5.01–6.50; Bad >6.50 mm/m','Aligned'),
        ('2023 initial conditions','Three corridors; 946, 693 and 839 observations','Aligned'),
        ('Markov probabilities','Reported matrices rounded to 4 decimal places; rows normalized for computation','Rounding'),
        ('Hazard-rate reproduction','Computed versus Table 4-26: max absolute difference ≈ 0.00207','Small mismatch'),
        ('Life expectancy','Calculated from reported hazard rates: A006 ≈9.36, A002 ≈12.34, A001 ≈9.58, BM ≈9.62 years; thesis narrative attaches these values to different road labels','Discrepancy'),
        ('Treatment logic','Thesis model: Do-Nothing, patch +1 state, overlay +2 states; excludes reconstruction','Review'),
        ('Unlimited funding model','Uses continuous expected segments and allows Bad → Good overlay, which goes beyond the thesis model','Exploratory'),
        ('Budget scenarios','Continuous expected-segment flows; corridor caps of 100%, 44.6% or 30% of the reference budget','Implemented'),
        ('Costs','Patching 8.4–17.5; overlay 280–497.5 USD 000/km; ESAL interpolation is code assumption','Assumption'),
    ]
    st.dataframe(pd.DataFrame(checks,columns=['Item','Finding','Status']),hide_index=True,use_container_width=True)
    road=st.selectbox('Transition matrix',selected,format_func=lambda r:f'{r} — {ROADS[r]}')
    p=np.asarray(P[road]); st.dataframe(pd.DataFrame(p,index=STATES,columns=STATES).style.format('{:.4f}'),use_container_width=True)
    fig=px.imshow(p,text_auto='.4f',x=STATES,y=STATES,color_continuous_scale='Blues',aspect='auto',title=f'{road} annual transition probabilities')
    st.plotly_chart(plot_style(fig,390),use_container_width=True)
    ##st.caption('um.py. Results require independent methodological validation before publication.')
with downloads_tab:
    st.subheader('Export reproducible projections')
    st.download_button(
        'Download all budget scenarios (CSV)',
        budget_results().to_csv(index=False, float_format='%.6f').encode('utf-8'),
        file_name=CSV_NAME, mime='text/csv',
    )
    st.download_button('Download Do-Nothing projections (CSV)',base.to_csv(index=False).encode(),file_name='donothing_2023_2033.csv',mime='text/csv')
    opt=optimized()
    if not opt.empty:st.download_button('Download exploratory optimized maintenance results (CSV)',opt.to_csv(index=False).encode(),file_name='maintenance_exploratory.csv',mime='text/csv')
    ##st.markdown('**Reference values:** annual transition matrices and 2023 counts are embedded in this app so the Do-Nothing tab works without other files.')
