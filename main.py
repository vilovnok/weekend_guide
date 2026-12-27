from nodes.node_01_scope_communication import run_node_01


if __name__ == "__main__":

    run_node_01(
        input_path="./data/input.json",
        output_path="./results/node_01/node_01_results.json",

        provider="вшкусе",
        model="GigaChat-4-708B-A41B",

        temperature=0.1,
        top_p=1.0,

        max_workers=10,
    )