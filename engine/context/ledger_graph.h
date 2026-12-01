// The decision ledger as a scope graph, format `lookback-ledger-graph/1` (tools/compaction/ledger_graph.py): scope
// nodes (product, module, part), entries with status and superseded_by / conflict edges, and a history per entry. The
// engine ledger (Evergreen) is the working copy; this file converts it from and to the document that the tools, the
// viewer and the app exchange. Nothing is deleted on the way: a superseded entry keeps its place, its edge and its
// history.
#pragma once

#include "context/evergreen.h"
#include "models/chat/chat.h"

namespace tona::context {

using json = server::json;

// The document of a ledger: nodes from the scope paths ("a > b > c" is a chain product > module > part), one entry per
// item, a contains edge per node, superseded_by and conflict edges per entry
json ledger_to_graph(const Evergreen& ev);

// The ledger of a document: the scope of an entry is the path of its node, "new" is current; statuses the ledger does
// not know stay as they are (they are not in force). Empty ledger if the document is not of this format.
Evergreen ledger_from_graph(const json& doc);

}  // namespace tona::context
