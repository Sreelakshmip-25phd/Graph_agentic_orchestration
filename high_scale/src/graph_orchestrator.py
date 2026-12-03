"""`full_graph`: the proposed system of the extended framework with the
global agent's flat memory replaced by graph memory. Every other
mechanism and setting is the `full` system's (same constructor)."""
from graph_global_agent import GraphGlobalAgent
from orchestrator import HierarchicalOrchestrator


class GraphOrchestrator(HierarchicalOrchestrator):
    name = "full_graph"

    def __init__(self, *, embedder, topo, **kw):
        self._graph_args = {"topo": topo, "embedder": embedder}
        super().__init__(embedder=embedder, topo=topo, **kw)

    def make_global(self, llm, catalog, zone_ids, **flags):
        return GraphGlobalAgent(llm, catalog, zone_ids, **self._graph_args, **flags)

    def on_failure(self, t, zone):
        super().on_failure(t, zone)
        self.global_.on_zone_failure(t, zone)

    def on_outcome(self, t, req_id, outcome):
        self.global_.on_outcome(t, req_id, outcome)

    def on_preempt_outcome(self, t, victim_id, victim_type, migrated):
        self.global_.on_preempt_outcome(t, victim_id, victim_type, migrated)

    def export_graph(self):
        return self.global_.export()
