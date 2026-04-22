# Improvements

## Added: Interactive Paper Explorer Dashboard (`app_explorer.py`)

**Category:** No usable demo (for non-GPU users)

### Problem

The existing Gradio demos (`scripts/app_ursa_t2i.py`, `scripts/app_ursa_ti2v.py`) require a CUDA GPU to run, making URSA inaccessible to most reviewers, collaborators, and developers who want to understand the framework before committing GPU resources.

### Solution

Added a **Plotly Dash** interactive dashboard (`app_explorer.py`) that runs on CPU and provides five tabs:

| Tab | Description |
|-----|-------------|
| **Overview** | Paper summary, key benchmark stats, architecture pipeline diagram, and links |
| **Benchmarks** | Interactive bar charts comparing URSA against 10+ methods on GenEval, DPG-Bench, VBench, and UDM-GRPO reinforcement learning gains |
| **Model Zoo** | Cards for all 4 released models with specs, benchmark scores, and HuggingFace links |
| **Evaluation** | Browse all 11 VBench evaluation dimensions and explore sample prompts from GenEval, DPG-Bench, and per-dimension VBench prompt sets |
| **Code Generator** | Dropdown-selectable Python snippets for T2I, TI2V, I2V, and long V2V autoregressive generation |

### Before

- Only GPU users could interact with the project.
- No visual way to compare benchmarks or explore evaluation data.
- New users had to read through the README and paper to understand capabilities.

### After

- Any user can `pip install dash plotly pandas && python app_explorer.py` and explore everything locally on CPU.
- Interactive charts make benchmark comparisons immediately clear (URSA vs. continuous/discrete methods).
- Code generator provides copy-paste snippets for all four generation modes.
- Evaluation prompt explorer surfaces the 550+ evaluation prompts across benchmarks.

### Launch

```bash
pip install dash plotly pandas
python app_explorer.py
# Opens at http://127.0.0.1:8050
```
