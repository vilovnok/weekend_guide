
from nodes.node_01_scope_communication import run_node_01
from nodes.node_02_demo import run_node_02
from nodes.node_03 import run_node_03


if __name__ == "__main__":

    # ========================================================
    # NODE 01 — Scope & Communication
    # ========================================================

    run_node_01(
        input_path="./data/input.json",
        output_path="./results/node_01/node_01_results.json",

        provider="direct",
        model="GigaChat-4-708B-A41B",

        temperature=0.1,
        top_p=1.0,

        max_workers=10,
        overwriter=False,
    )

    # ========================================================
    # NODE 02 — Factual Accuracy
    # ========================================================

    run_node_02(
        input_path="./data/input.json",
        output_path="./results/node_02/node_02_results.json",

        provider="vsellm",
        model="google/gemini-3.1-flash-lite",

        temperature=0.1,
        top_p=1.0,

        max_workers=8,
        overwriter=False,
    )

    # run_node_02(
    #     input_path="data/input.json",
    #     output_path="results/node_02/node_02_results.json",

    #     # Уровень 1 — GigaChat
    #     provider="direct",
    #     model="GigaChat-4-708B-A41B",

    #     # Уровень 2 — Gemini через VseLLM
    #     gemini_provider="vsellm",
    #     gemini_model="google/gemini-3.1-pro-preview",

    #     temperature=0.1,
    #     top_p=1.0,
    #     max_workers=5,

    #     overwriter=True,
    # )


    # ========================================================
    # NODE 03 — User Constraints & Dialogue Consistency
    # ========================================================

    run_node_03(
        input_path="./data/input.json",
        output_path="./results/node_03/node_03_results.json",
        errors_path="./results/node_03/node_03_errors.json",

        provider="direct",
        model="GigaChat-4-708B-A41B",

        temperature=0.1,
        top_p=1.0,

        max_workers=10,

        max_retries=3,
        retry_delay=2,

        checkpoint_every=10,
        overwriter=False,
    )
