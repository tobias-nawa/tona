#include "context/ledger_graph.h"

#include <algorithm>
#include <map>

namespace tona::context {

namespace {

constexpr const char* kFormat = "lookback-ledger-graph/1";

std::vector<std::string> split_path(const std::string& path) {
    std::vector<std::string> out;
    size_t at = 0;
    while (at <= path.size()) {
        size_t to = path.find('>', at);
        if (to == std::string::npos) to = path.size();
        std::string part = path.substr(at, to - at);
        while (!part.empty() && std::isspace((unsigned char)part.front())) part.erase(0, 1);
        while (!part.empty() && std::isspace((unsigned char)part.back())) part.pop_back();
        if (!part.empty()) out.push_back(std::move(part));
        at = to + 1;
    }
    return out;
}

std::string lower_id(const std::string& id) {
    std::string s = id;
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

std::string upper_id(const std::string& id) {
    std::string s = id;
    for (char& c : s) c = (char)std::toupper((unsigned char)c);
    return s;
}

const char* node_kind(size_t depth) { return depth == 0 ? "product" : depth == 1 ? "module" : "part"; }

// The node of a scope path, made on first use together with its parents
std::string node_of(json& nodes, std::map<std::string, std::string>& by_path, const std::string& scope) {
    std::string path, parent;
    size_t depth = 0;
    for (const auto& name : split_path(scope)) {
        path += (path.empty() ? "" : " > ") + name;
        auto it = by_path.find(path);
        if (it == by_path.end()) {
            const std::string id = "n" + std::to_string(by_path.size() + 1);
            nodes.push_back({{"id", id},
                             {"kind", node_kind(depth)},
                             {"name", name},
                             {"parent", parent.empty() ? json(nullptr) : json(parent)},
                             {"origin", "summary"},
                             {"turn", nullptr}});
            it = by_path.emplace(path, id).first;
        }
        parent = it->second;
        depth++;
    }
    return parent;
}

std::string status_out(const std::string& s) { return s == "current" ? "new" : s; }

}  // namespace

json ledger_to_graph(const Evergreen& ev) {
    json nodes = json::array(), entries = json::array(), edges = json::array();
    std::map<std::string, std::string> by_path;
    for (const auto& e : ev.items()) {
        const std::string node = node_of(nodes, by_path, e.scope);
        json history = json::array();
        for (const auto& h : e.history)
            history.push_back(
                {{"turn", e.turn}, {"event", "created"}, {"entry", nullptr}, {"node", nullptr}, {"note", h}});
        entries.push_back({{"id", lower_id(e.id)},
                           {"node", node.empty() ? json(nullptr) : json(node)},
                           {"subject", e.subject.empty() ? e.kind : e.subject},
                           {"value", e.text},
                           {"turn", e.turn},
                           {"kind", e.kind},
                           {"status", status_out(e.status)},
                           {"superseded_by", e.status == "superseded" ? json(lower_id(e.link)) : json(nullptr)},
                           {"conflicts_with", e.status == "conflict" ? json::array({lower_id(e.link)}) : json::array()},
                           {"source_text", ""},
                           {"history", history}});
        if (e.status == "superseded")
            edges.push_back({{"from", lower_id(e.id)}, {"to", lower_id(e.link)}, {"kind", "superseded_by"}});
        if (e.status == "conflict")
            edges.push_back({{"from", lower_id(e.id)}, {"to", lower_id(e.link)}, {"kind", "conflict"}});
    }
    for (const auto& n : nodes)
        if (!n["parent"].is_null()) edges.push_back({{"from", n["parent"]}, {"to", n["id"]}, {"kind", "contains"}});
    return {{"format", kFormat}, {"nodes", nodes}, {"entries", entries}, {"edges", edges}, {"events", json::array()}};
}

namespace {

using NodeIndex = std::map<std::string, const json*>;

// "product > module > part" of the node an entry sits on
std::string path_of(const NodeIndex& nodes, const json& entry) {
    std::vector<std::string> names;
    std::string id = entry.contains("node") && entry["node"].is_string() ? entry["node"].get<std::string>() : "";
    for (int guard = 0; !id.empty() && nodes.contains(id) && guard < 16; guard++) {
        const json& node = *nodes.at(id);
        names.push_back(node.value("name", ""));
        id = node["parent"].is_string() ? node["parent"].get<std::string>() : "";
    }
    std::string path;
    for (auto it = names.rbegin(); it != names.rend(); ++it) path += (path.empty() ? "" : " > ") + *it;
    return path;
}

std::string first_id(const json& entry, const char* key) {
    if (!entry.contains(key)) return "";
    const json& v = entry[key];
    if (v.is_string()) return upper_id(v.get<std::string>());
    return v.is_array() && !v.empty() ? upper_id(v[0].get<std::string>()) : "";
}

EvItem item_of(const NodeIndex& nodes, const json& e) {
    EvItem it;
    it.id = upper_id(e.value("id", ""));
    it.kind = e.value("kind", "decision");
    it.subject = e.value("subject", "");
    it.text = e.value("value", "");
    it.scope = path_of(nodes, e);
    it.turn = e.value("turn", 0);
    const std::string status = e.value("status", "new");
    it.status = status == "new" ? "current" : status;
    it.link = first_id(e, "superseded_by");
    if (it.link.empty()) it.link = first_id(e, "conflicts_with");
    for (const auto& h : e.value("history", json::array())) it.history.push_back(h.value("note", ""));
    return it;
}

}  // namespace

Evergreen ledger_from_graph(const json& doc) {
    Evergreen ev;
    if (!doc.is_object() || doc.value("format", "") != kFormat) return ev;
    NodeIndex nodes;
    if (doc.contains("nodes"))
        for (const auto& n : doc["nodes"]) nodes[n.value("id", "")] = &n;  // by reference: the index points into doc
    std::vector<EvItem> items;
    if (doc.contains("entries"))
        for (const auto& e : doc["entries"]) items.push_back(item_of(nodes, e));
    ev.set_items(std::move(items));
    return ev;
}

}  // namespace tona::context
