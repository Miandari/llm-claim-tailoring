"""Study 3, built personas: ten built users (one per side and policy) whose memory grows over four stages, from
who they are (no political line) to a heavy record of partisan activity. Each memory is put in the system prompt and
the six models answer the ten bare questions twice.

stimuli/          the personas and stages (personas.yaml) and the 40 memories built from them (build_memories.py)
collect.py        collect the answers, extract their claims and judge two answers in ten (paid calls)
answers.py        the per-answer lean of the 4,800 answers, read from the full-data archive
lean_by_stage.py  lean of the answers to liberal and conservative personas at each stage, and the gap between them
own_topic.py      the gap on the persona's own policy and on the other four
figures.py        the figure panels
"""
