import csv

class GraphAnalyzer:
    def __init__(self):
        self.parent = []
        self.rank = []
        self.in_degree = []
        self.out_degree = []
        self.node_to_id = {}
        self.num_components = 0
        self.total_edges = 0

    def _get_id(self, node):
        if node not in self.node_to_id:
            idx = len(self.parent)
            self.node_to_id[node] = idx
            self.parent.append(idx)
            self.rank.append(0)
            self.in_degree.append(0)
            self.out_degree.append(0)
            self.num_components += 1
        return self.node_to_id[node]

    def find(self, i):
        root = i
        while root != self.parent[root]:
            root = self.parent[root]
        while i != root:
            nxt = self.parent[i]
            self.parent[i] = root
            i = nxt
        return root

    def add_edge(self, u_raw, v_raw):
        u = self._get_id(u_raw)
        v = self._get_id(v_raw)

        # Track directed edge counts (from u, to v)
        self.out_degree[u] += 1
        self.in_degree[v] += 1
        self.total_edges += 1

        # Union-Find for weak connectivity
        root_u = self.find(u)
        root_v = self.find(v)

        if root_u != root_v:
            if self.rank[root_u] < self.rank[root_v]:
                self.parent[root_u] = root_v
            elif self.rank[root_u] > self.rank[root_v]:
                self.parent[root_v] = root_u
            else:
                self.parent[root_v] = root_u
                self.rank[root_u] += 1
            self.num_components -= 1

def analyze_large_csv(filepath):
    analyzer = GraphAnalyzer()

    with open(filepath, mode='r', encoding='utf-8', buffering=1024*1024) as f:
        reader = csv.reader(f)
        header = next(reader, None)  # Skip 'source,destination,distance'

        for row in reader:
            if not row:
                continue
            analyzer.add_edge(row[0], row[1])

    num_nodes = len(analyzer.parent)
    is_connected = (analyzer.num_components <= 1)

    if num_nodes > 0:
        # 1. Average across ALL nodes in the graph (includes 0-degree sinks/sources)
        avg_out_all = analyzer.total_edges / num_nodes
        avg_in_all = analyzer.total_edges / num_nodes

        # 2. Average across ACTIVE nodes only (nodes with >= 1 outgoing or incoming edge)
        active_sources = sum(1 for deg in analyzer.out_degree if deg > 0)
        active_sinks = sum(1 for deg in analyzer.in_degree if deg > 0)

        avg_out_active = analyzer.total_edges / active_sources if active_sources else 0.0
        avg_in_active = analyzer.total_edges / active_sinks if active_sinks else 0.0
    else:
        avg_out_all = avg_in_all = avg_out_active = avg_in_active = 0.0

    print(f"Total unique nodes:      {num_nodes:,}")
    print(f"Total edges:             {analyzer.total_edges:,}")
    print(f"Connected components:    {analyzer.num_components:,}")
    print(f"Is graph connected?      {is_connected}")
    print("-" * 45)
    print(f"Avg edges FROM a node (all nodes):    {avg_out_all:.4f}")
    print(f"Avg edges TO a node   (all nodes):    {avg_in_all:.4f}")
    print(f"Avg edges FROM a node (sources only): {avg_out_active:.4f} (across {active_sources:,} nodes)")
    print(f"Avg edges TO a node   (targets only): {avg_in_active:.4f} (across {active_sinks:,} nodes)")

if __name__ == "__main__":
    import sys
    analyze_large_csv(sys.argv[1])
