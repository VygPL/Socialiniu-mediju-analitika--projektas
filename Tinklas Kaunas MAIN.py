import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import geopandas as gpd
from shapely.geometry import Point
import folium
from networkx.algorithms.community import greedy_modularity_communities
import datetime as dt
from itertools import combinations
import random


# --------------------------------------------------GTFS duomneų užkrovimas -------------------------------------
routes = pd.read_csv("routes.txt")
trips = pd.read_csv("trips.txt")
stop_times = pd.read_csv("stop_times.txt")
stops = pd.read_csv("stops.txt")



# --------------------------------------------------NetworkX grafas-----------------------------------------------
G = nx.Graph()

# Mazgai
for _, row in stops.iterrows():
    G.add_node(
        row["stop_id"],
        name=row["stop_name"],
        lat=row["stop_lat"],
        lon=row["stop_lon"]
    )

# sustojimų ir atskirų kelionių rūšiavimas
stop_times_sorted = stop_times.sort_values(["trip_id", "stop_sequence"])

# Build edges from consecutive stops with weight = number of trips using that link
for trip_id, group in stop_times_sorted.groupby("trip_id"):
    group = group.sort_values("stop_sequence")
    prev = None
    for _, row in group.iterrows():
        cur = row["stop_id"]
        if prev is not None and prev != cur:
            if G.has_edge(prev, cur):
                G[prev][cur]["trips"] += 1
            else:
                G.add_edge(prev, cur, trips=1)
        prev = cur


# ----------------------------------------------- Tinklo parametrai ---------------------------
print("Mazgai:", G.number_of_nodes())
print("Kraštinės:", G.number_of_edges())
print("Tankumas:", nx.density(G))

# Degree, betweenness, closeness parametrai
degree_centrality = nx.degree_centrality(G)
betweenness = nx.betweenness_centrality(G, weight=None)
closeness = nx.closeness_centrality(G)

# Priskiriamos metrikos, kaip mazgų savybės 
nx.set_node_attributes(G, degree_centrality, "deg_c")
nx.set_node_attributes(G, betweenness, "bet_c")
nx.set_node_attributes(G, closeness, "clo_c")

if nx.is_connected(G):
    avg_path_length = nx.average_shortest_path_length(G)
else:
    largest_cc = max(nx.connected_components(G), key=len)
    G_sub = G.subgraph(largest_cc).copy()
    avg_path_length = nx.average_shortest_path_length(G_sub)
    print("Ilgiausias kelias:", avg_path_length)

# Tankumas, klasterizacija
density = nx.density(G)
avg_clustering = nx.average_clustering(G)

print("Density:", density)
print("Vidutinis klasterizavimo koeficientas:", avg_clustering)
print("Vidutinis kelio ilgis:", avg_path_length)

# Top 10 stotelių pagal skirtingas metrikas
def top10(metric_dict):
    return sorted(metric_dict.items(), key=lambda x: x[1], reverse=True)[:10]

print("\nTop 10 degree:")
print(top10(degree_centrality))

print("\nTop 10 betweenness:")
print(top10(betweenness))

print("\nTop 10 closeness:")
print(top10(closeness))



#--------------------------------------- NetworkX tinklo topologija-----------------------------------------

bet = nx.betweenness_centrality(G)
bet_values = list(bet.values())

pos = nx.spring_layout(G, k=0.20, iterations=300, seed=42)

plt.figure(figsize=(16, 16))

nodes = nx.draw_networkx_nodes(
    G,
    pos,
    node_size=15,
    node_color=bet_values,
    cmap=plt.cm.plasma,
    alpha=0.9
)

nx.draw_networkx_edges(
    G,
    pos,
    edge_color='gray',
    alpha=0.5,
)

plt.title("Kauno mazgų grafikas, nuspalvintas pagal Betweenness-Centrality parametrą", fontsize=18)

# legenda
cbar = plt.colorbar(nodes)
cbar.set_label("Betweenness Centrality parametras", fontsize=14)

plt.axis("off")
plt.show()


# -------------------------------------------------- Kauno sustojimų tinklo žemelapis-------------------------------------
center_lat = stops["stop_lat"].mean()
center_lon = stops["stop_lon"].mean()

m = folium.Map(location=[center_lat, center_lon], zoom_start=12)

for _, row in stops.iterrows():
    folium.CircleMarker(
        location=[row["stop_lat"], row["stop_lon"]],
        radius=4,
        popup=row["stop_name"],
        color="black",
        fill=True,
        fill_opacity=0.8
    ).add_to(m)

stops_indexed = stops.set_index("stop_id")

# Pridedama route_id prie stop_times
trips_routes = trips[["trip_id", "route_id"]].drop_duplicates()
st_times_full = stop_times.merge(trips_routes, on="trip_id", how="left")

# unikalu maršrutai
trip_ids = st_times_full["trip_id"].unique()


# Spalvos
trip_ids_sorted = sorted(trip_ids)

color_list = [
    "red", "blue", "green", "purple", "orange",
    "darkred", "lightblue", "lightgreen", "cadetblue",
    "pink", "gray", "black"
]

trip_colors = {
    trip_id: color_list[i % len(color_list)]
    for i, trip_id in enumerate(trip_ids_sorted)
}


# Piešiami maršrutai
for trip_id in trip_ids:
    trip_stops = (
        st_times_full[st_times_full["trip_id"] == trip_id]
        .sort_values("stop_sequence")
    )

    coords = []
    for _, row in trip_stops.iterrows():
        sid = row["stop_id"]
        if sid in stops_indexed.index:
            coords.append((
                stops_indexed.loc[sid, "stop_lat"],
                stops_indexed.loc[sid, "stop_lon"]
            ))

    if len(coords) > 1:
        folium.PolyLine(
            locations=coords,
            weight=4,
            color=trip_colors[trip_id],
            opacity=0.85,
            tooltip=f"Trip {trip_id}"
        ).add_to(m)


m.save("KAUNAS_bus_network.html")
print("\nIšsaugota į: Kaunas_bus_network.html")

# -------------------------------------------------- Centrality žemėlapis ---------------------------------------------

#  betweenness normalizavimas
bet_vals = np.array(list(betweenness.values()))
b_min, b_max = bet_vals.min(), bet_vals.max()

def scale_bet(b):
    if b_max == b_min:
        return 5
    return 3 + 12 * (b - b_min) / (b_max - b_min)

# Centras žemėlapio
center_lat = stops["stop_lat"].mean()
center_lon = stops["stop_lon"].mean()

m_cent = folium.Map(location=[center_lat, center_lon], zoom_start=12)

# stotelių pridėjimas su betweeness
for stop_id, attrs in G.nodes(data=True):
    lat = attrs["lat"]
    lon = attrs["lon"]
    name = attrs["name"]
    b = betweenness.get(stop_id, 0.0)
    radius = scale_bet(b)

    folium.CircleMarker(
        location=[lat, lon],
        radius=radius,
        popup=f"{name}<br>Betweenness={b:.5f}",
        color="red" if b > np.percentile(bet_vals, 90) else "blue",
        fill=True,
        fill_opacity=0.8,
    ).add_to(m_cent)

m_cent.save("KAUNAS_centrality_map.html")
print("Centrality žemėlapis išsaugotas į: KAUNAS_centrality_map.html")



#------------------------------------------------------ Bendruomenių vaizdaviams ---------------------------------

communities = list(greedy_modularity_communities(G))
print("Bendruomenių skaičius:", len(communities))

# Priskirti kiekvieną stotelę su bendruomenės ID
comm_map = {}
for i, comm in enumerate(communities):
    for node in comm:
        comm_map[node] = i

nx.set_node_attributes(G, comm_map, "community")

# atsitiktinės spalvos kiekvienai bendruomenei
colors = {}
for c in set(comm_map.values()):
    colors[c] = f"#{random.randint(0,0xFFFFFF):06x}"

m_comm = folium.Map(location=[center_lat, center_lon], zoom_start=12)

for stop_id, attrs in G.nodes(data=True):
    lat = attrs["lat"]
    lon = attrs["lon"]
    name = attrs["name"]
    c = attrs["community"]

    folium.CircleMarker(
        location=[lat, lon],
        radius=5,
        color=colors[c],
        fill=True, 
        fill_opacity=0.9,
        popup=f"{name}<br>Community {c}"
    ).add_to(m_comm)

m_comm.save("KAUNAS_community_map.html")
print("Community map saved to KAUNAS_community_map.html")

# --------------------------------------------------Skirtas pasirinkto maršruto išryškinimui -------------------------------------

"""
selected_trip =  8143191

trip_stops = (
    st_times_full[st_times_full["trip_id"] == selected_trip]
    .sort_values("stop_sequence")
)

coords = []
for _, row in trip_stops.iterrows():
    sid = row["stop_id"]
    coords.append((
        stops_indexed.loc[sid, "stop_lat"],
        stops_indexed.loc[sid, "stop_lon"]
    ))

folium.PolyLine(
    locations=coords,
    weight=7,
    color="yellow",
    opacity=1.0,
    tooltip=f"Selected trip {selected_trip}"
).add_to(m)

"""

#------------------------------------------------------------ Prieinamumas ------------------------------

# maršrutai, per sustojimą(stop_times.txt + trips.txt)
st_routes = stop_times.merge(trips[["trip_id", "route_id"]], on="trip_id", how="left")
routes_per_stop = (
    st_routes.groupby("stop_id")["route_id"]
    .nunique()
    .to_dict()
)

nx.set_node_attributes(G, routes_per_stop, "n_routes")

m = folium.Map(location=[center_lat, center_lon], zoom_start=12)

for stop_id, data in G.nodes(data=True):
    lat, lon = data["lat"], data["lon"]
    name = data["name"]
    n_routes = data.get("n_routes", 0)
    clo = data.get("clo_c", 0)

    radius = 3 + 2 * n_routes
    popup = f"{name}<br>routes={n_routes}<br>closeness={clo:.4f}"

    folium.CircleMarker(
        location=[lat, lon],
        radius=radius,
        popup=popup,
        color="green" if n_routes >= 4 else "blue",
        fill=True,
        fill_opacity=0.7
    ).add_to(m)

m.save("KAUNAS_accessibility.html")


#------------------------------------ Pagrindinių stotelių top 10 ----------------------------------

# Apjungia maršrutą (route_id) ir stop_times.txt laikus, kad žinoti kuriam maršrutui eilutės priklauso
st_routes = stop_times.merge(
    trips[["trip_id", "route_id"]],
    on="trip_id",
    how="left"
)

# Unikalių maršrutų skaičius kiekvienoje stotelėje
routes_per_stop = (
    st_routes.groupby("stop_id")["route_id"]
    .nunique()
    .reset_index(name="n_routes")
)

#"stop_times.txt įvykių skaičius"
stop_events = (
    st_routes.groupby("stop_id")["trip_id"]
    .count()
    .reset_index(name="n_stop_events")
)

# apjungima s
transfer_stats = (
    routes_per_stop
    .merge(stop_events, on="stop_id", how="left")
    .merge(stops[["stop_id", "stop_name"]], on="stop_id", how="left")
)

# rikiavimas: daugiau maršrutų aukščiau, daugiau laikų žemiau
transfer_stats = transfer_stats.sort_values(
    by=["n_routes", "n_stop_events"],
    ascending=False
)

top10_transfer_stops = transfer_stats.head(10)

# betweenness paverčiu į DataFrame
bet_df = pd.DataFrame.from_dict(
    betweenness, orient="index", columns=["betweenness"]
).reset_index().rename(columns={"index": "stop_id"})

transfer_stats_with_bet = transfer_stats.merge(bet_df, on="stop_id", how="left")

#NaNs į 0
transfer_stats_with_bet["betweenness"] = transfer_stats_with_bet["betweenness"].fillna(0)


transfer_stats_with_bet = transfer_stats_with_bet.sort_values(
    by=["n_routes", "betweenness", "n_stop_events"],
    ascending=[False, False, False]
)

top10_transfer_stops_bet = transfer_stats_with_bet.head(10)

print("\n 10 Stotelių patogiausių persėdimui:")
for _, row in top10_transfer_stops_bet.iterrows():
    print(
        f"Stotelė {row['stop_id']} – {row['stop_name']}: "
        f"{row['n_routes']} maršrutų skaičius, bet={row['betweenness']:.5f}, "
        f"{row['n_stop_events']} atvykimų/išvykimų laikų"
    )


#------------------------- Maršrutų persidengimas ---------------------------------------

route_stop = (
    st_routes[["route_id", "stop_id"]]
    .drop_duplicates()
)

# Persidengimų skaičius tarp maršrutų(bendrų sotelių skaičius)
overlap_list = []

for stop_id, group in route_stop.groupby("stop_id"):
    routes_at_stop = list(group["route_id"].unique())
    for r1, r2 in combinations(sorted(routes_at_stop), 2):
        overlap_list.append((r1, r2))

overlap_df = (
    pd.DataFrame(overlap_list, columns=["route1", "route2"])
    .value_counts()
    .reset_index(name="shared_stops")
)

print(overlap_df.sort_values("shared_stops", ascending=False).head(20))


# Stotelių skaičius per maršrutą
stops_per_route = (route_stop.groupby("route_id")["stop_id"].nunique().reset_index(name="n_stops_route"))

#Stotelių poros
pairs = []

for stop_id, group in route_stop.groupby("stop_id"):
    routes_at_stop = list(group["route_id"].unique())
    if len(routes_at_stop) < 2:
        continue
    for r1, r2 in combinations(sorted(routes_at_stop), 2):
        pairs.append((r1, r2))

overlap_df = (
    pd.DataFrame(pairs, columns=["route1", "route2"])
    .value_counts()
    .reset_index(name="shared_stops")
)

print("Maršrutų persidengimo lentelė(5 eilutės):")
print(overlap_df.head())

# Apjungimas
overlap_df = overlap_df.merge(
    stops_per_route.rename(columns={"route_id": "route1", "n_stops_route": "n1"}),
    on="route1",
    how="left"
).merge(
    stops_per_route.rename(columns={"route_id": "route2", "n_stops_route": "n2"}),
    on="route2",
    how="left"
)

# Maršrutų persidengimo santykiai
overlap_df["overlap_ratio_min"] = overlap_df["shared_stops"] / overlap_df[["n1", "n2"]].min(axis=1)
overlap_df["overlap_ratio_max"] = overlap_df["shared_stops"] / overlap_df[["n1", "n2"]].max(axis=1)
# Jakarto indeksas
overlap_df["jaccard"] = overlap_df["shared_stops"] / (overlap_df["n1"] + overlap_df["n2"] - overlap_df["shared_stops"])

# Ribų nustatymas
MIN_SHARED_STOPS = 10
MIN_OVERLAP_RATIO = 0.7

candidates = overlap_df[
    (overlap_df["shared_stops"] >= MIN_SHARED_STOPS) &
    (overlap_df["overlap_ratio_min"] >= MIN_OVERLAP_RATIO)
].copy()

# maršrutų pavadinimų prijungimas
routes_info = routes[["route_id", "route_short_name", "route_long_name"]]

candidates = (
    candidates
    .merge(routes_info.rename(columns={
        "route_id": "route1",
        "route_short_name": "route1_short",
        "route_long_name": "route1_long"
    }), on="route1", how="left")
    .merge(routes_info.rename(columns={
        "route_id": "route2",
        "route_short_name": "route2_short",
        "route_long_name": "route2_long"
    }), on="route2", how="left")
)

# rikiavimas
candidates = candidates.sort_values(
    by=["overlap_ratio_min", "jaccard", "shared_stops"],
    ascending=False
)

print("\nTop 20 maršrutų porų, kurias galbūt galima optimizuoti, nes persidengia:")
for _, row in candidates.head(20).iterrows():
    print(
        f"Routes {row['route1_short']}–{row['route2_short']} "
        f"({row['route1']}–{row['route2']}): "
        f"shared_stops={row['shared_stops']}, "
        f"overlap_min={row['overlap_ratio_min']:.2f}, "
        f"jaccard={row['jaccard']:.2f}, "
        f"n1={row['n1']}, n2={row['n2']}"
    )

#-------------------------------------------Metrikų eksportavima į CSV-----------------------------------------------------

metrics_df = pd.DataFrame.from_dict({
    n: {
        "stop_name": G.nodes[n]["name"],
        "lat": G.nodes[n]["lat"],
        "lon": G.nodes[n]["lon"],
        "deg_c": degree_centrality.get(n, 0),
        "bet_c": betweenness.get(n, 0),
        "clo_c": closeness.get(n, 0),
        "n_routes": G.nodes[n].get("n_routes", 0),
        "community": G.nodes[n].get("community", -1)
    }
    for n in G.nodes()
}, orient="index")

metrics_df.to_csv("KAUNAS_stop_network_metrics.csv", index_label="stop_id")
