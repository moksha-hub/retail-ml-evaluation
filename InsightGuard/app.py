import streamlit as st
import pandas as pd
from guard import verify
from benchmark import cases,fit

st.set_page_config(page_title="InsightGuard · Claim audit",layout="wide")
st.caption("INSIGHTGUARD   /   RETAIL ANALYTICS     •     EXPERIMENT 02")
st.title("Check a weekly sales claim")
df=pd.read_csv('weekly.csv')
@st.cache_resource
def train():
    data=pd.DataFrame(cases(df))
    return fit(data[~data.hold])
a,b=st.columns(2)
market=a.selectbox('Market',sorted(df.market.unique()),index=sorted(df.market.unique()).index('United Kingdom'))
subset=df[df.market==market]
date=b.selectbox('Week starting',list(reversed(subset.week_start.tolist())))
row=subset[subset.week_start==date].iloc[0]
a,b,c=st.columns(3)
a.metric('Gross sales',f"£{row.revenue:,.2f}")
b.metric('Orders',row.orders)
c.metric('Week-on-week',f"{row.growth:+.1f}%")
mode=st.radio("Example",['Correct','Wrong amount','Unsupported cause','Wrong week'],horizontal=True)
value=row.revenue+(100 if mode=='Wrong amount' else 0)
week=date if mode!='Wrong week' else str((pd.Timestamp(date)-pd.Timedelta(days=7)).date())
example=f"Revenue was £{value:.2f} for {week}"+(' attributed to advertising' if mode=='Unsupported cause' else '')
claim=st.text_input('One claim, with the market fixed above',example,key=market+date+mode)
issues=verify(claim,row)
if issues:
    st.warning('Review required · '+', '.join(issues))
    if 'unknown qualifier' in issues and train().predict([claim])[0]:
        st.write('The classifier suspects an unsupported explanation. Check the evidence manually.')
else:
    st.success('Matches the selected weekly record within the supported grammar.')
st.caption('Gross positive invoice lines in GBP. Unknown wording goes to review. The source contains no campaign attribution.')
with st.expander('Inspect source records'):
    st.dataframe(subset,hide_index=True)
with st.expander('Browse controlled tests'):
    st.dataframe(pd.read_csv('predictions.csv',keep_default_na=False),hide_index=True)

