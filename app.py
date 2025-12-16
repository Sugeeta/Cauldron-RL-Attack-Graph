import streamlit as st
import networkx as nx
import numpy as np
from collections import defaultdict
import plotly.graph_objects as go

# --- Sample dataset ---
edges = [
    ("Internet","VPNGateway","CVE-2025-1010","High",0.65,3),
    ("VPNGateway","WebServer","CVE-2025-1011","Critical",0.8,5),
    ("Internet","WebServer","CVE-2025-1234","High",0.7,3),
    ("WebServer","AppServer","CVE-2025-2020","High",0.75,3),
    ("WebServer","FileServer","CVE-2025-4321","Medium",0.6,2),
    ("AppServer","Database","CVE-2025-2021","Critical",0.85,5),
    ("FileServer","MailServer","CVE-2025-3030","High",0.7,3),
    ("Database","DomainController","CVE-2025-8765","Critical",0.8,5),
    ("MailServer","DomainController","CVE-2025-9999","High",0.7,3),
    ("LoggingServer","DomainController","CVE-2025-6500","Medium",0.5,2),
]

START_NODE = "Internet"
TARGET_NODE = "DomainController"

SEV_PENALTY = {"Critical":6,"High":3,"Medium":1,"Low":0}
SEV_COLOR = {"Critical":"#8B0000","High":"#FF8C00","Medium":"#1E90FF","Low":"#708090"}

edge_labels = [f"{s}→{t} | {cve} ({se})" for s,t,cve,se,p,c in edges]

def build_graph(active_severities, active_edges):
    G = nx.DiGraph()
    for s,t,cve,se,p,c in edges:
        label = f"{s}→{t} | {cve} ({se})"
        if se in active_severities and label in active_edges:
            G.add_edge(s,t,cve=cve,severity=se,prob=p,cost=c)
    return G

def actions_from(G,s): return list(G.successors(s))

def reward_for(G,s,a,target,step_penalty,terminal_reward):
    d = G[s][a]
    if a==target: return terminal_reward
    return step_penalty - SEV_PENALTY.get(d["severity"],0) - d["cost"] + d["prob"]

def q_learning(G,start,target,episodes,alpha,gamma,epsilon,step_penalty,terminal_reward):
    Q=defaultdict(lambda:defaultdict(float))
    for _ in range(episodes):
        s=start
        for _ in range(200):
            acts=actions_from(G,s)
            if not acts: break
            a = np.random.choice(acts) if np.random.rand()<epsilon else max(acts,key=lambda x:Q[s][x])
            r=reward_for(G,s,a,target,step_penalty,terminal_reward)
            s_next=a; done=(s_next==target)
            best_next=max(Q[s_next].values(),default=0.0)
            Q[s][a]+=alpha*(r+(0 if done else gamma*best_next)-Q[s][a])
            s=s_next
            if done: break
    return Q

def policy_edges(G,Q):
    return [(s,max(actions_from(G,s),key=lambda a:Q[s][a])) for s in G.nodes if actions_from(G,s)]

def make_fig(G,policy):
    pos=nx.spring_layout(G,seed=42)
    node_trace=go.Scatter(
        x=[pos[n][0] for n in G.nodes],
        y=[pos[n][1] for n in G.nodes],
        mode="markers+text",
        text=[n for n in G.nodes],
        textposition="top center",
        marker=dict(
            size=20,
            color=[
                "#3CB371" if n==START_NODE else "#FF6347" if n==TARGET_NODE else "lightblue"
                for n in G.nodes
            ],
        ),
        hoverinfo="text",
    )
    edge_traces=[]
    for u,v,d in G.edges(data=True):
        edge_traces.append(go.Scatter(
            x=[pos[u][0],pos[v][0],None],
            y=[pos[u][1],pos[v][1],None],
            mode="lines",
            line=dict(width=2,color=SEV_COLOR.get(d["severity"],"#708090")),
            hoverinfo="text",
            text=f"{u}→{v} | {d['cve']} ({d['severity']}) | Prob={d['prob']} Cost={d['cost']}"
        ))
    pol_x,pol_y=[],[]
    for u,v in policy:
        if G.has_edge(u,v):
            pol_x+=[pos[u][0],pos[v][0],None]
            pol_y+=[pos[u][1],pos[v][1],None]
    pol_trace=go.Scatter(x=pol_x,y=pol_y,mode="lines",line=dict(width=4,color="red"),hoverinfo="none")
    fig=go.Figure([pol_trace,node_trace]+edge_traces)
    fig.update_layout(title="Attack Graph with RL Policy",showlegend=False,
                      xaxis=dict(showgrid=False,zeroline=False,showticklabels=False),
                      yaxis=dict(showgrid=False,zeroline=False,showticklabels=False))
    return fig

# --- Streamlit UI ---
st.title("Cauldron-style Attack Graph with RL")

sevs = st.multiselect("Active severities", ["Critical","High","Medium","Low"], default=["Critical","High","Medium"])
step_penalty = st.selectbox("Step penalty", [-10,-5,-3,-2,-1,0], index=4)
terminal_reward = st.selectbox("Terminal reward", [5,10,20,30,40,50], index=2)
alpha = st.selectbox("Learning rate (alpha)", [0.1,0.2,0.3,0.5], index=1)
gamma = st.selectbox("Discount factor (gamma)", [0.7,0.8,0.9,0.95], index=2)
epsilon = st.selectbox("Exploration rate (epsilon)", [0.05,0.1,0.2,0.3], index=1)
episodes = st.selectbox("Episodes", [500,1000,2000,5000], index=1)
active_edges = st.multiselect("Disable edges (simulate patching)", edge_labels, default=edge_labels)

# Build graph and run RL
G = build_graph(sevs, active_edges)
Q = q_learning(G, START_NODE, TARGET_NODE, episodes=episodes,
               alpha=alpha,gamma=gamma,epsilon=epsilon,
               step_penalty=step_penalty,terminal_reward=terminal_reward)
pol = policy_edges(G,Q)

fig = make_fig(G,pol)
st.plotly_chart(fig, use_container_width=True)