# Query distillation for the library chatbot

A small model turns a free-text library question into a JSON query plan, and code runs the plan on the
catalogue. The model never writes titles or counts itself.

**Status:** finished and connected to `library_chatbot.py` and `agent.py`. The manual review of 50 teacher solutions is still to do.

## Results

264 held-out questions; none of their topics, titles or authors appear in training. "Exact" means the plan returned exactly the
right records or number. "Repaired" adds `repair.py`, which fixes small slips using the catalogue.

| Model | Exact | Repaired | With a typo (31) | GPU s per question | Tokens |
|---|---|---|---|---|---|
| Teacher, Qwen2.5-7B | 92.0% | 97.0% | 74% | | |
| 0: Phi-3.5-mini, untrained, rules in the prompt | 68.9% | 70.5% | 65% | 2.74 | 99 |
| A: trained on plans only | 89.0% | 93.6% | 65% | 0.33 | 46 |
| B: trained on reasoning + plan | 90.2% | 95.8% | 65% | 0.60 | 99 |
| **C: step by step** | **95.1%** | **98.9%** | **81%** | 0.33 | 46 |
| C on a laptop, 4-bit (GTX 1650 4 GB) | 92.0% | 96.2% | 81% | 2.5 (wall) | |

- The chatbots use the 4-bit version. The 8-bit version (4.1 GB) took about 8 s per question in a partial run on the same laptop, so it
  was dropped; its accuracy was not measured.
- C beats A and B (paired tests, p < 0.001). Its lead over the teacher is not significant (p = 0.12).
- C saw every question twice (once for the plan, once for the reasoning), so part of its lead over A may come from more training steps.
  Each student was trained once.
- `repair.py` was written after looking at some test mistakes, and the test typos are the kind it corrects. Treat "Repaired" as optimistic.
- The questions come from templates reworded by the teacher, not from real users.
- Teacher solutions: 881 of 900 accepted, 9 removed afterwards for a wrong plan, 872 used for training.

## Using it

With Ollama running and the model `query-c-q4` installed, both chatbots use it automatically; without it they work as before.
`python local_model.py "Books on heat transfer under 400 pages, not from Springer"` tries one question.
To install the model, run `ollama create query-c-q4 -f Modelfile.q4_k_m` in `student_run/student_C_gguf`. The `.gguf` file is not in git.

| File | What it does |
|---|---|
| `answerer.py` | Connects the model to the chatbots, and decides what stays with the regex |
| `router.py` | Regex for commands and ISBNs, model for the rest |
| `local_model.py` | Asks the model through Ollama and runs its plan |
| `repair.py` | Fixes small slips in a plan before it runs: typos, author name order, a missing type |
| `plans.py` | Plan format, checking and running |
| `catalog.py` | Loads and indexes the catalogue; normalises publishers, places and authors |
| `kaggle_1_teacher.ipynb` | Training, part 1: question generator, and the teacher's solutions with their checks |
| `kaggle_2_students.ipynb` | Training, part 2: the three students, evaluation and export |
| `test_answerer.py`, `test_repair.py` | `python -m unittest discover` (no catalogue, GPU or Ollama needed) |

The notebooks contain all the training code. The questions, solutions and raw outputs are not in this repository, because they include
titles and authors from the library's catalogue.

## Rules worth knowing

- **Pages** come from `Illustration`, then `Pages`; 10-5,000 only. Unlabelled 1800-2030 is treated as a
  publication year, and multi-volume sets and page ranges as unknown.
- **Unknown values never match**, even for "not from X": a book with no publisher is left out.
- **Authors** are matched on the whole normalised name. Questions only use names no other catalogue name could
  also refer to. "Robinson, J." could still be two people if both were typed that way; the data can't show it.
- **Titles** match whole words, folding plurals only, so topics are about title words, not true subjects.
- **Places** fold spelling (New York / NewYork) but not renamed cities (Bombay / Mumbai).
