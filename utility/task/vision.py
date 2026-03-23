from graphviz import Digraph


def add_block_vision_node(block, graph_vision, merge_event=True):
    label = f"[Block]: {block.__class__.__name__}\n"
    if block.__class__.__name__ == 'CFGBlock':
        if merge_event:
            event_list = block.events
            label += f"[Nums ]: {len(event_list)}\n"
            for event in event_list:
                label += f"[Event]: {event.__class__.__name__}\n"
    elif block.__class__.__name__ == 'FLOWBlock':
        label += f"[Cond ]: {block.extend_type} ({block.condition})\n"

    graph_vision.node(f"Block{block.id}", label=label, shape='box')
    return graph_vision


def add_event_vision_node(event, graph_vision):
    label = f"[Event]: {event.__class__.__name__}\n"
    graph_vision.node(f"Event{event.id}", label=label, shape='egg')
    return graph_vision


def link_block2block_node(father_node, son_node, graph_vision):
    graph_vision.edge(f"Block{father_node.id}", f"Block{son_node.id}")


def link_block2event_node(father_node, son_node, graph_vision):
    graph_vision.edge(f"Block{father_node.id}", f"Event{son_node.id}")


def build_vision(block, graph_vision=None, graph_include=False, merge_event=True):
    if graph_vision is None:
        graph_vision = Digraph()
    if not graph_include:
        add_block_vision_node(block, graph_vision, merge_event)

    if merge_event:
        if block.son_block is not None:
            for son_block in block.son_block:
                add_block_vision_node(son_block, graph_vision)
                link_block2block_node(block, son_block, graph_vision)
                if son_block.__class__.__name__ != 'CFGBlock':
                    build_vision(son_block, graph_vision, graph_include=True, merge_event=merge_event)
    else:
        if block.son_block is not None:
            for son_block in block.son_block:
                add_block_vision_node(son_block, graph_vision, merge_event)
                link_block2block_node(block, son_block, graph_vision)
                if son_block.__class__.__name__ == 'CFGBlock':
                    assert son_block.son_block is None
                    for event in son_block.events:
                        add_event_vision_node(event, graph_vision)
                        link_block2event_node(son_block, event, graph_vision)
                else:
                    build_vision(son_block, graph_vision, graph_include=True, merge_event=merge_event)
        else:
            if block.__class__.__name__ == 'CFGBlock':
                assert block is not None
                for event in block.events:
                    add_event_vision_node(event, graph_vision)
                    link_block2event_node(block, event, graph_vision)
    return graph_vision
