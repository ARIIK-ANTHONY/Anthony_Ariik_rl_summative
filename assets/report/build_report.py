"""Build the assignment report from the CSV results and figures in this folder."""
from __future__ import annotations

import csv
import statistics
import sys
from pathlib import Path
from xml.sax.saxutils import escape

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
ALGORITHMS = ("dqn", "reinforce", "a2c", "ppo")
NAMES = {"dqn": "DQN", "reinforce": "REINFORCE", "a2c": "A2C", "ppo": "PPO"}
FIGURES = {
    "environment": OUT / "fig_environment.png",
    "returns": OUT / "fig_cumulative_rewards.png",
    "stability": OUT / "fig_training_stability.png",
    "convergence": OUT / "fig_convergence.png",
    "generalization": OUT / "fig_generalization.png",
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def fmt(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}"


def eval_row(rows, scenario: str, policy: str, mode: str | None = None):
    return next(
        row for row in rows
        if row["scenario"] == scenario and row["policy"] == policy
        and (mode is None or row["mode"] == mode)
    )


def changed_settings(algo: str, row: dict, baseline: dict) -> str:
    display = {
        "learning_rate": "learning rate",
        "gamma": "gamma",
        "replay_buffer_size": "replay buffer",
        "batch_size": "batch size",
        "eps_end": "epsilon end",
        "eps_decay_frames": "epsilon decay",
        "target_update_tau": "target tau",
        "hidden_size": "hidden units",
        "frames_per_batch": "frames per update",
        "gae_lambda": "GAE lambda",
        "entropy_coef": "entropy bonus",
        "critic_coef": "critic weight",
        "clip_epsilon": "clip epsilon",
        "ppo_epochs": "PPO epochs",
    }
    ignored = {"run_name", "algo", "episodes", "mean_reward_last20"}
    changes = [
        f"{display.get(key, key)} = {row[key]}"
        for key in row
        if key not in ignored and row[key] != baseline.get(key)
    ]
    return ", ".join(changes) if changes else "baseline"


def sweep_rows(algo: str):
    rows = [
        row for row in read_rows(ROOT / "logs" / f"{algo}_runs.csv")
        if row["run_name"].startswith(f"{algo}_run")
    ]
    rows.sort(key=lambda row: int(row["run_name"].rsplit("run", 1)[1]))
    baseline = rows[0]
    return [
        [
            row["run_name"].rsplit("run", 1)[1],
            changed_settings(algo, row, baseline),
            row["episodes"],
            fmt(float(row["mean_reward_last20"])),
        ]
        for row in rows
    ]


def configured_baselines():
    return {
        "DQN": "lr=0.001, gamma=0.98, replay=20,000, batch=128, epsilon 1.00 to 0.05, target tau=0.01.",
        "REINFORCE": "lr=0.0003, gamma=0.98, two 128-unit layers, 600 frames per update.",
        "A2C": "lr=0.0003, gamma=0.98, GAE lambda=0.95, entropy=0.01, critic weight=0.5.",
        "PPO": "lr=0.0003, gamma=0.98, GAE lambda=0.95, clip=0.2, four epochs per batch.",
    }


def selected_config_rows():
    rows = read_rows(ROOT / "logs" / "final_selection.csv")
    return [
        [NAMES[algo], row["candidate_run"], fmt(float(row["validation_reward"]), 2),
         "yes" if row["chosen"] == "yes" else "no"]
        for algo in ALGORITHMS
        for row in rows if row["algorithm"] == algo
    ]


def evaluation_table(rows, scenario: str):
    policies = [
        ("DQN", "greedy"),
        ("PPO", "sampled"),
        ("A2C", "sampled"),
        ("REINFORCE", "sampled"),
        ("Scripted tutor", "reference"),
        ("Nearest first", "reference"),
        ("Random", "reference"),
    ]
    result = []
    for policy, mode in policies:
        row = eval_row(rows, scenario, policy, mode)
        result.append([
            policy,
            f"{fmt(float(row['mean_reward']))} +/- {fmt(float(row['ci95']))}",
            fmt(float(row["mean_points"])),
            fmt(float(row["mean_learners_kept"])),
            f"{float(row['dead_tablet_rate']) * 100:.0f}%",
        ])
    return result


def observation_rows():
    from environment.custom_env import ClassroomTutorEnv

    return [
        [
            f"{row['name']} ({row['count']})",
            f"{row['description']} Encoding: {row['encoding']}; range {row['range']}.",
            f"{row['source']}. Updated {row['cadence']}.",
        ]
        for row in ClassroomTutorEnv.OBSERVATION_TABLE
    ]


def add_docx_table(doc, headers, rows, font_size=8):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for cell, text in zip(table.rows[0].cells, headers):
        cell.text = str(text)
        for run in cell.paragraphs[0].runs:
            run.bold = True
            run.font.size = Pt(font_size)
    for row in rows:
        cells = table.add_row().cells
        for cell, text in zip(cells, row):
            cell.text = str(text)
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(0)
                for run in paragraph.runs:
                    run.font.size = Pt(font_size)
    doc.add_paragraph().paragraph_format.space_after = Pt(1)
    return table


def add_docx_image(doc, path: Path, width=6.9):
    if path.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(path), width=Inches(width))


def add_docx_page_title(doc, title):
    doc.add_heading(title, level=1)


def set_docx_styles(doc):
    normal = doc.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(9)
    normal.paragraph_format.space_after = Pt(4)
    for name in ("Heading 1", "Heading 2"):
        doc.styles[name].font.name = "Arial"
        doc.styles[name].font.color.rgb = RGBColor(31, 70, 105)
    doc.styles["Heading 1"].font.size = Pt(15)
    doc.styles["Heading 2"].font.size = Pt(11)
    for section in doc.sections:
        section.top_margin = Inches(0.55)
        section.bottom_margin = Inches(0.55)
        section.left_margin = Inches(0.6)
        section.right_margin = Inches(0.6)


def pdf_styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportTitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=22, leading=27, textColor=colors.HexColor("#1f4669"),
        alignment=TA_CENTER, spaceAfter=12,
    ))
    styles.add(ParagraphStyle(
        name="ReportH1", parent=styles["Heading1"], fontName="Helvetica-Bold",
        fontSize=14, leading=17, textColor=colors.HexColor("#1f4669"),
        spaceBefore=2, spaceAfter=7,
    ))
    styles.add(ParagraphStyle(
        name="ReportH2", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=10, leading=12, textColor=colors.HexColor("#385c78"),
        spaceBefore=5, spaceAfter=4,
    ))
    styles.add(ParagraphStyle(
        name="ReportBody", parent=styles["BodyText"], fontName="Helvetica",
        fontSize=8.5, leading=11, spaceAfter=5,
    ))
    styles.add(ParagraphStyle(
        name="ReportSmall", parent=styles["BodyText"], fontName="Helvetica",
        fontSize=7, leading=8.4, spaceAfter=2,
    ))
    styles.add(ParagraphStyle(
        name="ReportCaption", parent=styles["BodyText"], fontName="Helvetica-Oblique",
        fontSize=7.5, leading=9, alignment=TA_CENTER, spaceBefore=2, spaceAfter=6,
    ))
    return styles


def pdf_table(headers, rows, widths, font_size=7.2):
    style = pdf_styles()
    data = [[Paragraph(escape(str(value)), style["ReportSmall"]) for value in headers]]
    data.extend([
        [Paragraph(escape(str(value)), style["ReportSmall"]) for value in row]
        for row in rows
    ])
    table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce8f1")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#1f4669")),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#b7c3cc")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
    ]))
    return table


def pdf_image(path: Path, width=7.15 * inch):
    if not path.exists():
        return Spacer(1, 1)
    image = Image(str(path))
    image.drawWidth = width
    image.drawHeight = width * image.imageHeight / image.imageWidth
    return image


def story_paragraph(text, styles, style_name="ReportBody"):
    return Paragraph(escape(text).replace("\n", "<br/>"), styles[style_name])


def add_page_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(0.6 * inch, 0.35 * inch, "Mission-Based Reinforcement Learning")
    canvas.drawRightString(7.9 * inch, 0.35 * inch, str(doc.page))
    canvas.restoreState()


def make_docx(eval_rows, convergence_rows, seed_rows):
    from environment.custom_env import ClassroomTutorEnv

    doc = Document()
    set_docx_styles(doc)

    dqn = eval_row(eval_rows, "unseen_start", "DQN", "greedy")
    scripted = eval_row(eval_rows, "unseen_start", "Scripted tutor", "reference")
    random = eval_row(eval_rows, "unseen_start", "Random", "reference")

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("Mission-Based Reinforcement Learning")
    run.bold = True
    run.font.size = Pt(22)
    run.font.color.rgb = RGBColor(31, 70, 105)
    subtitle = doc.add_paragraph("A classroom tutor cart for Juba, South Sudan")
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("Student: ______________________________")
    doc.add_paragraph("Course: _______________________________")
    doc.add_paragraph("Date: ______________________________")
    doc.add_heading("Short summary", level=2)
    doc.add_paragraph(
        "I built a small classroom simulation where a battery-powered tutor cart chooses "
        "which learner to help, when to charge, and when to wait. I trained DQN, REINFORCE, "
        "A2C and PPO on the same environment. The best learned policy was DQN: it averaged "
        f"{fmt(float(dqn['mean_reward']))} task return on 100 unseen starts. A scripted "
        f"reference still did better at {fmt(float(scripted['mean_reward']))}; random play "
        f"averaged {fmt(float(random['mean_reward']))}. The results are useful, but they do "
        "not show that every algorithm learned safe battery management."
    )
    doc.add_paragraph(
        "The sweep used 44 configurations in total: 14 DQN runs and 10 runs for each policy "
        "method. Each sweep run used 30,000 frames. Results are evaluated without the battery "
        "shaping bonus so different discount settings can be compared on the same task return."
    )

    doc.add_page_break()
    add_docx_page_title(doc, "1. Mission and environment")
    doc.add_paragraph(
        "The project is based on my capstone idea of supporting learners in a Juba classroom "
        "with an AI tutor. A February 2025 Eye Radio report said Juba Girls Primary had "
        "registered 35 pupils, compared with more than 500 at the same time the previous year. "
        "The headmistress linked that drop to economic hardship. I use the report as context "
        "for learner retention; the power cuts and cart movement in my simulation are design "
        "assumptions, not facts reported in that story."
    )
    doc.add_paragraph(
        "The classroom is a 10 by 7 grid with six learner desks, a charger in a corner and a "
        "cart that starts at cell (5, 6) with a full battery. At reset, all six learners are "
        "present with full patience and random starting gaps from 0 to 0.35. A school term "
        "lasts up to 150 ticks. A help or charge action makes the cart follow a shortest path, "
        "and every cell walked advances the classroom clock. Walking costs 0.006 battery per "
        "cell and a help costs another 0.04. Charging takes up to three ticks and adds 0.20 "
        "battery per tick when power is on; power cuts occur with probability 0.04 per tick "
        "and return with probability 0.08. Learners who are not helped continue to struggle; "
        "if their patience reaches zero, they leave for the rest of the episode."
    )
    add_docx_image(doc, FIGURES["environment"], width=6.8)
    doc.add_paragraph(
        "Figure 1. Pixel-art classroom rendered by the project. The display shows the cart, "
        "learner needs, battery, power status and term progress."
    )
    doc.add_paragraph(
        "This is sequential rather than a one-time ranking problem: a long trip changes the "
        "cart position, battery and term clock, while learner needs change during the trip. "
        "Charging can protect later decisions but costs time now, and power may be unavailable."
    )
    doc.add_paragraph(
        "This makes RL useful for comparing choices over time: a short-term help can earn "
        "points now, while a longer route to charge can prevent the cart from becoming stranded "
        "later. The effect of each choice depends on the current battery, learner gaps, patience "
        "and power state."
    )

    doc.add_page_break()
    add_docx_page_title(doc, "2. Actions, observations and rewards")
    action_rows = [[str(k), value] for k, value in ClassroomTutorEnv.ACTION_MEANINGS.items()]
    add_docx_table(doc, ["Action", "What it does"], action_rows, font_size=7.5)
    doc.add_heading("Observation mapping", level=2)
    obs_rows = observation_rows()
    add_docx_table(doc, ["Field and count", "Meaning and encoding", "Proposed source and update"], obs_rows, font_size=7)
    doc.add_paragraph(
        "These sensor names describe a possible integration path, not real sensors connected "
        "in this project. The simulator sends the 30 normalized values directly to the policy. "
        "The HTTP policy API can accept that vector or named sensor values and returns a "
        "discrete action."
    )
    doc.add_heading("Reward and end conditions", level=2)
    doc.add_paragraph(
        "A useful help earns four points per unit of struggle removed. Each tick costs 0.01; "
        "wasted actions cost 0.15; learner dropout costs 4; a dead tablet away from the charger "
        "costs 5; and each learner still present at the end adds 2. The episode ends when the "
        "term clock reaches 150, the battery dies away from the mat, or all learners leave."
    )
    doc.add_paragraph(
        "Battery guidance uses F(s,s') = gamma*Phi(s') - Phi(s), where Phi is three times "
        "battery charge capped at 0.5. The training discount is passed into the environment. "
        "I set final-state potential to zero so the shaping term follows the finite-episode "
        "formula. During evaluation, I remove that guidance term from the reported task return."
    )

    doc.add_page_break()
    add_docx_page_title(doc, "3. Algorithms and experiment setup")
    doc.add_paragraph(
        "DQN learns action values with replay and a target network. REINFORCE updates the "
        "policy from episode returns. A2C updates an actor and critic together, and PPO reuses "
        "rollouts with a clipped policy objective. All four use the same Gymnasium environment "
        "and TorchRL wrappers. The policy-gradient methods share the same two-layer network "
        "shape within each run."
    )
    doc.add_heading("Sweep design", level=2)
    doc.add_paragraph(
        "I changed one hyperparameter at a time from a baseline. Each configuration used "
        "30,000 frames and training seed 0. This makes the sweep budget comparable, but there "
        "is only one seed per hyperparameter setting, so small score differences may be noise. "
        "I used three candidate configurations per algorithm, trained the candidates with the "
        "final budget, and selected among them on 30 validation classrooms (seeds 3000 onward)."
    )
    doc.add_paragraph(
        "Final policy evaluation uses 100 unseen starting classrooms (seeds 5000 onward) and a "
        "separate stress test with 2.5 times as many power cuts and 1.5 times faster learner "
        "struggle. The report's main score is task return without shaping. Ninety-five percent "
        "confidence intervals are computed from the 100 test episodes."
    )
    doc.add_heading("Baseline settings", level=2)
    for name, description in configured_baselines().items():
        doc.add_paragraph(f"{name}: {description}", style="List Bullet")
    doc.add_paragraph(
        "For final checkpoints, DQN used 30,000 frames while REINFORCE, A2C and PPO used "
        "150,000. The sweep comparison has equal frame budgets; this final-checkpoint budget "
        "difference is a limitation when comparing the four selected policies."
    )

    doc.add_page_break()
    add_docx_page_title(doc, "4. Hyperparameter sweep results")
    for algo in ("dqn", "reinforce"):
        doc.add_heading(NAMES[algo], level=2)
        add_docx_table(
            doc,
            ["Run", "Setting changed from baseline", "Episodes", "Mean shaped return, last 20"],
            sweep_rows(algo),
            font_size=7,
        )
    doc.add_paragraph(
        "The sweep returns above include battery guidance and are used to compare settings "
        "within each algorithm, not as the final cross-algorithm score. DQN's highest sweep "
        "setting was the faster epsilon decay (run 12, +38.0 versus +27.1 for baseline). "
        "A higher target tau of 0.05 performed poorly (+5.1). For REINFORCE, 300 frames per "
        "update gave +16.3 versus +14.4 for baseline, while a learning rate of 0.003 gave +9.9. "
        "These are single-seed observations, not proof that the setting will always win."
    )

    doc.add_page_break()
    add_docx_page_title(doc, "5. Hyperparameter sweep results (continued)")
    for algo in ("a2c", "ppo"):
        doc.add_heading(NAMES[algo], level=2)
        add_docx_table(
            doc,
            ["Run", "Setting changed from baseline", "Episodes", "Mean shaped return, last 20"],
            sweep_rows(algo),
            font_size=7,
        )
    doc.add_paragraph(
        "A2C's critic weight of 1.0 was the highest last-20 result (+16.9 versus +14.2 baseline), "
        "but the best validation candidate was run 1, not run 9. Removing the entropy bonus "
        "reduced the sweep return to +9.0. PPO's lower GAE lambda (0.90) produced +15.8 versus "
        "+13.5 baseline; using only two PPO epochs reduced it to +9.5. This suggests that "
        "rollout reuse and advantage settings mattered, although one seed per setting limits "
        "the strength of that conclusion."
    )
    doc.add_heading("Final candidate selection", level=2)
    add_docx_table(doc, ["Algorithm", "Candidate", "Validation task return", "Selected"], selected_config_rows(), font_size=7)

    doc.add_page_break()
    add_docx_page_title(doc, "6. Test results and generalization")
    doc.add_paragraph(
        "DQN was the strongest learned policy on normal unseen starts: "
        f"{fmt(float(dqn['mean_reward']))} +/- {fmt(float(dqn['ci95']))} task return, "
        f"{fmt(float(dqn['mean_learners_kept']))} learners kept, and "
        f"{float(dqn['dead_tablet_rate'])*100:.0f}% dead tablets. It still did not beat the "
        f"scripted tutor ({fmt(float(scripted['mean_reward']))} +/- "
        f"{fmt(float(scripted['ci95']))}), which kept "
        f"{fmt(float(scripted['mean_learners_kept']))} learners and had no dead tablets."
    )
    doc.add_heading("Normal unseen starts", level=2)
    add_docx_table(doc, ["Policy", "Task return +/- 95% CI", "Points", "Learners kept", "Dead tablet rate"],
                   evaluation_table(eval_rows, "unseen_start"), font_size=7)
    doc.add_heading("Stress test", level=2)
    add_docx_table(doc, ["Policy", "Task return +/- 95% CI", "Points", "Learners kept", "Dead tablet rate"],
                   evaluation_table(eval_rows, "stress_test"), font_size=7)
    add_docx_image(doc, FIGURES["generalization"], width=6.85)
    doc.add_paragraph(
        "Figure 2. Mean task return with the shaping bonus removed. The right panel changes "
        "both power-cut frequency and learner struggle rate, so it is a harder scenario rather "
        "than a direct estimate of a real school."
    )

    doc.add_page_break()
    add_docx_page_title(doc, "7. Learning behaviour")
    doc.add_paragraph(
        "The smoothed shaped-return curve shows DQN making its largest gain after roughly "
        "episode 500. The operational convergence calculation reached 90% of DQN's final "
        "improvement at episode 627 of 1,104. PPO reached it at episode 5,037 of 6,018. A2C "
        "and REINFORCE did not meet the rule: their shaped return moved by less than three "
        "points from the first-50 to final-20%-episode average."
    )
    add_docx_image(doc, FIGURES["returns"], width=6.8)
    doc.add_paragraph("Figure 3. Episode and cumulative shaped training return; the reference policies are not plotted on this scale.")
    add_docx_image(doc, FIGURES["stability"], width=6.8)
    doc.add_paragraph(
        "Figure 4. DQN loss and policy entropy per update. PPO entropy falls during training; "
        "A2C and REINFORCE stay close to the entropy of a uniform eight-action policy. This "
        "fits the evaluation: they continue to choose help often but rarely charge."
    )
    add_docx_image(doc, FIGURES["convergence"], width=6.2)
    doc.add_paragraph("Figure 5. Convergence rule uses the shaped training return and is descriptive, not a statistical test.")

    doc.add_page_break()
    add_docx_page_title(doc, "8. Seed check, limitations and conclusion")
    doc.add_paragraph(
        "I retrained the selected settings with two extra training seeds and evaluated each "
        "checkpoint on 100 unseen starts. DQN task return was "
        + ", ".join(fmt(float(row["mean_reward"])) for row in seed_rows if row["algo"] == "dqn")
        + "; PPO was "
        + ", ".join(fmt(float(row["mean_reward"])) for row in seed_rows if row["algo"] == "ppo")
        + "; A2C was "
        + ", ".join(fmt(float(row["mean_reward"])) for row in seed_rows if row["algo"] == "a2c")
        + "; REINFORCE was "
        + ", ".join(fmt(float(row["mean_reward"])) for row in seed_rows if row["algo"] == "reinforce")
        + ". DQN varied more between seeds than the policy-gradient results, so I would not "
        "describe one checkpoint as a guaranteed outcome."
    )
    doc.add_heading("Limitations", level=2)
    for text in [
        "The classroom, learner gaps, patience and power cuts are simulated. No real student, sensor or school data was used.",
        "A scripted tutor still beat the learned policies. DQN also fell from 47.7 on normal starts to 20.0 in the stress test, and its mean learners kept fell to 1.7.",
        "The sampled PPO, A2C and REINFORCE policies often let the battery die. Their action shares show very little charging; this is a genuine failure mode, not a result to hide.",
        "Sweep configurations each had one training seed. The extra-seed study checks only the selected configurations, not every hyperparameter setting.",
        "Final training budgets differed: 30,000 frames for DQN and 150,000 for the policy-gradient models. The sweep itself used 30,000 frames for every configuration.",
        "The observation sources are proposed integration sources. Cadence and sensor noise are simplified, and the environment does not test whether a real classroom could collect these signals reliably.",
    ]:
        doc.add_paragraph(text, style="List Bullet")
    doc.add_heading("Conclusion", level=2)
    doc.add_paragraph(
        "The project shows that this mission can be represented as a sequential RL task with "
        "persistent state, trade-offs and measurable outcomes. In my current experiment DQN "
        "learned the strongest policy, but it did not beat a simple scripted rule and it was "
        "less reliable under the stress test. The next step is to improve charging behaviour, "
        "test more training seeds and add uncertainty to the simulated observations before "
        "claiming the system is ready for classroom use."
    )
    doc.add_heading("References", level=2)
    references = [
        "Africa-Press / Eye Radio. (2025, February 7). Juba schools see low enrollment rate on reopening weeks. https://www.africa-press.net/south-sudan/all-news/juba-schools-see-low-enrollment-rate-on-reopening-weeks",
        "Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. Nature, 518, 529-533. https://doi.org/10.1038/nature14236",
        "Mnih, V., et al. (2016). Asynchronous methods for deep reinforcement learning. Proceedings of ICML, 48, 1928-1937.",
        "Ng, A. Y., Harada, D., & Russell, S. (1999). Policy invariance under reward transformations: Theory and application to reward shaping. Proceedings of ICML, 278-287.",
        "Schulman, J., et al. (2017). Proximal policy optimization algorithms. arXiv:1707.06347. https://arxiv.org/abs/1707.06347",
        "Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. Machine Learning, 8, 229-256.",
        "TorchRL contributors. TorchRL documentation. https://docs.pytorch.org/rl/stable/",
    ]
    for reference in references:
        doc.add_paragraph(reference, style="List Number")

    path = OUT / "Mission_Based_RL_Report.docx"
    doc.save(path)
    return path


def make_pdf(eval_rows, convergence_rows, seed_rows):
    from environment.custom_env import ClassroomTutorEnv

    styles = pdf_styles()
    doc = SimpleDocTemplate(
        str(OUT / "Mission_Based_RL_Report.pdf"),
        pagesize=letter,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.5 * inch,
        bottomMargin=0.55 * inch,
        title="Mission-Based Reinforcement Learning",
        author="Student",
    )
    story = []
    dqn = eval_row(eval_rows, "unseen_start", "DQN", "greedy")
    scripted = eval_row(eval_rows, "unseen_start", "Scripted tutor", "reference")
    random = eval_row(eval_rows, "unseen_start", "Random", "reference")

    story += [
        Spacer(1, 0.7 * inch),
        Paragraph("Mission-Based Reinforcement Learning", styles["ReportTitle"]),
        Paragraph("A classroom tutor cart for Juba, South Sudan", styles["ReportH2"]),
        Spacer(1, 0.25 * inch),
        story_paragraph("Student: ______________________________", styles),
        story_paragraph("Course: _______________________________", styles),
        story_paragraph("Date: ______________________________", styles),
        Spacer(1, 0.2 * inch),
        Paragraph("Short summary", styles["ReportH2"]),
        story_paragraph(
            "I built a classroom simulation where a battery-powered tutor cart chooses which "
            "learner to help, when to charge, and when to wait. I trained DQN, REINFORCE, A2C "
            "and PPO on the same environment. DQN was the strongest learned policy, averaging "
            f"{fmt(float(dqn['mean_reward']))} task return on 100 unseen starts. A scripted "
            f"reference still did better at {fmt(float(scripted['mean_reward']))}; random play "
            f"averaged {fmt(float(random['mean_reward']))}. The results do not show that every "
            "algorithm learned safe battery management."
        , styles),
        story_paragraph(
            "There were 44 sweep configurations: 14 DQN and 10 for each policy method. Every "
            "sweep used 30,000 frames. Final evaluation removes battery shaping so models with "
            "different discount settings are compared on the same task return.",
            styles,
        ),
        PageBreak(),
    ]

    story += [
        Paragraph("1. Mission and environment", styles["ReportH1"]),
        story_paragraph(
            "The project is based on my capstone idea of supporting learners in a Juba classroom "
            "with an AI tutor. A February 2025 Eye Radio report said Juba Girls Primary had "
            "registered 35 pupils, compared with more than 500 at the same time the previous "
            "year; the headmistress linked the drop to economic hardship. I use that report as "
            "context for retention. Power cuts and cart movement are simulation assumptions, "
            "not claims made by the report.",
            styles,
        ),
        story_paragraph(
            "The classroom is a 10 by 7 grid with six desks, a charger in a corner and a cart "
            "that starts at cell (5, 6) with full battery. At reset, all six learners are present "
            "with full patience and random starting gaps from 0 to 0.35. The term lasts up to "
            "150 ticks. Walking costs 0.006 battery per cell and helping costs another 0.04. "
            "Charging takes up to three ticks and adds 0.20 battery per tick when power is on; "
            "power cuts occur with probability 0.04 per tick and return with probability 0.08. "
            "Learners not helped continue to struggle and leave when patience reaches zero.",
            styles,
        ),
        pdf_image(FIGURES["environment"], 6.9 * inch),
        story_paragraph(
            "Figure 1. Pixel-art view of the classroom, showing the cart, learner needs, battery, "
            "power status and term progress.",
            styles, "ReportCaption",
        ),
        story_paragraph(
            "This is sequential rather than a one-time ranking problem. A trip changes the cart "
            "position, battery and term clock; learner needs change during the trip. Charging "
            "can protect later decisions but costs time now, and power may be unavailable.",
            styles,
        ),
        story_paragraph(
            "RL is useful here because the best action depends on the changing state: help now "
            "for points, or spend time reaching the charger to avoid becoming stranded later.",
            styles,
        ),
        PageBreak(),
    ]

    action_rows = [[str(k), value] for k, value in ClassroomTutorEnv.ACTION_MEANINGS.items()]
    story += [
        Paragraph("2. Actions, observations and rewards", styles["ReportH1"]),
        Paragraph("Action space", styles["ReportH2"]),
        pdf_table(["Action", "What it does"], action_rows, [0.6 * inch, 6.35 * inch]),
        Spacer(1, 5),
        Paragraph("Observation mapping", styles["ReportH2"]),
        pdf_table(
            ["Field and count", "Meaning, encoding and range", "Proposed source and update"],
            observation_rows(),
            [1.35 * inch, 2.75 * inch, 2.85 * inch],
        ),
        Spacer(1, 5),
        story_paragraph(
            "These are proposed data sources, not sensors connected in this project. The "
            "simulator sends 30 normalized values to the policy. The HTTP API accepts either "
            "the vector or named sensor values and returns an action.",
            styles,
        ),
        story_paragraph(
            "A useful help earns four points per unit of struggle removed. Each tick costs 0.01; "
            "wasted actions cost 0.15; learner dropout costs 4; a dead tablet away from the "
            "mat costs 5; and each learner still present at the end adds 2. The episode ends at "
            "150 ticks, if the battery dies away from the mat, or if all learners leave.",
            styles,
        ),
        story_paragraph(
            "Battery guidance is F(s,s') = gamma*Phi(s') - Phi(s), with Phi equal to three "
            "times battery capped at 0.5. The training discount is passed into the environment. "
            "Terminal potential is zero. Evaluation removes guidance from the reported task return.",
            styles,
        ),
        PageBreak(),
    ]

    story += [
        Paragraph("3. Algorithms and experiment setup", styles["ReportH1"]),
        story_paragraph(
            "DQN learns action values with replay and a target network. REINFORCE updates the "
            "policy from episode returns. A2C updates an actor and critic together, while PPO "
            "reuses rollouts with a clipped policy objective. All methods use the same "
            "Gymnasium environment and TorchRL wrappers.",
            styles,
        ),
        story_paragraph(
            "Each sweep changes one parameter from a baseline. Every configuration used "
            "30,000 frames and training seed 0: 14 DQN runs and 10 runs for each policy method. "
            "That makes the sweep budget comparable, but each setting has only one seed, so "
            "small differences may be noise.",
            styles,
        ),
        story_paragraph(
            "Three candidates per algorithm were trained at the final budget and compared on "
            "30 validation classrooms (seeds 3000 onward). Test results use 100 unseen "
            "classrooms (seeds 5000 onward). The stress test has 2.5 times more power cuts and "
            "1.5 times faster learner struggle. Confidence intervals are 95% intervals over "
            "the 100 episodes.",
            styles,
        ),
        Paragraph("Baseline settings", styles["ReportH2"]),
    ]
    for name, description in configured_baselines().items():
        story.append(story_paragraph(f"{name}: {description}", styles))
    story += [
        story_paragraph(
            "Final checkpoints use 30,000 frames for DQN and 150,000 for REINFORCE, A2C and "
            "PPO. The sweeps use an equal frame budget; the final checkpoint budget difference "
            "is a limitation in the comparison.",
            styles,
        ),
        PageBreak(),
    ]

    for title, algos in [
        ("4. Hyperparameter sweep results", ("dqn", "reinforce")),
        ("5. Hyperparameter sweep results (continued)", ("a2c", "ppo")),
    ]:
        story.append(Paragraph(title, styles["ReportH1"]))
        for algo in algos:
            story.append(Paragraph(NAMES[algo], styles["ReportH2"]))
            story.append(pdf_table(
                ["Run", "Changed setting", "Episodes", "Mean shaped return, last 20"],
                sweep_rows(algo),
                [0.45 * inch, 3.6 * inch, 0.8 * inch, 2.1 * inch],
            ))
            story.append(Spacer(1, 5))
        if "dqn" in algos:
            story.append(story_paragraph(
                "DQN's best sweep setting was faster epsilon decay (run 12, +38.0 versus +27.1 "
                "for baseline). A target tau of 0.05 gave only +5.1. REINFORCE's 300 frames "
                "per update gave +16.3 versus +14.4 baseline; learning rate 0.003 gave +9.9. "
                "These are single-seed results.",
                styles,
            ))
        else:
            story.append(story_paragraph(
                "A2C's critic weight 1.0 gave +16.9 versus +14.2 baseline, but the selected "
                "validation model came from run 1. Removing entropy gave +9.0. PPO's GAE "
                "lambda 0.90 gave +15.8 versus +13.5 baseline; two epochs gave +9.5. One "
                "seed per setting limits the strength of these comparisons.",
                styles,
            ))
        story.append(PageBreak())

    story += [
        Paragraph("6. Test results and generalization", styles["ReportH1"]),
        story_paragraph(
            f"DQN was the strongest learned policy on normal unseen starts: "
            f"{fmt(float(dqn['mean_reward']))} +/- {fmt(float(dqn['ci95']))} task return, "
            f"{fmt(float(dqn['mean_learners_kept']))} learners kept, and "
            f"{float(dqn['dead_tablet_rate'])*100:.0f}% dead tablets. The scripted reference "
            f"still scored {fmt(float(scripted['mean_reward']))} +/- "
            f"{fmt(float(scripted['ci95']))}, kept "
            f"{fmt(float(scripted['mean_learners_kept']))} learners and had no dead tablets.",
            styles,
        ),
        Paragraph("Normal unseen starts", styles["ReportH2"]),
        pdf_table(["Policy", "Return +/- 95% CI", "Points", "Kept", "Dead battery"],
                  evaluation_table(eval_rows, "unseen_start"),
                  [1.35 * inch, 1.45 * inch, 0.75 * inch, 0.8 * inch, 0.8 * inch]),
        Spacer(1, 4),
        Paragraph("Stress test", styles["ReportH2"]),
        pdf_table(["Policy", "Return +/- 95% CI", "Points", "Kept", "Dead battery"],
                  evaluation_table(eval_rows, "stress_test"),
                  [1.35 * inch, 1.45 * inch, 0.75 * inch, 0.8 * inch, 0.8 * inch]),
        Spacer(1, 6),
        pdf_image(FIGURES["generalization"], 7.0 * inch),
        story_paragraph(
            "Figure 2. Task return with the shaping bonus removed. The stress case changes "
            "power-cut frequency and learner struggle rate.",
            styles, "ReportCaption",
        ),
        PageBreak(),
    ]

    story += [
        Paragraph("7. Learning behaviour", styles["ReportH1"]),
        story_paragraph(
            "DQN's smoothed shaped return made its largest gain after about episode 500. The "
            "convergence rule reached 90% of its final improvement at episode 627 of 1,104. "
            "PPO reached that point at episode 5,037 of 6,018. A2C and REINFORCE did not meet "
            "the rule: their change from the first-50 to final-20%-episode average was below "
            "three points.",
            styles,
        ),
        pdf_image(FIGURES["returns"], 7.0 * inch),
        story_paragraph(
            "Figure 3. Episode and cumulative shaped training return. The reference lines are "
            "not shown because their evaluation return excludes shaping.",
            styles, "ReportCaption",
        ),
        pdf_image(FIGURES["stability"], 7.0 * inch),
        story_paragraph(
            "Figure 4. DQN loss and policy entropy. PPO entropy falls over its updates, while "
            "A2C and REINFORCE stay near the entropy of a uniform eight-action policy.",
            styles, "ReportCaption",
        ),
        pdf_image(FIGURES["convergence"], 6.1 * inch),
        story_paragraph("Figure 5. Convergence uses shaped training return and is descriptive, not a statistical test.", styles, "ReportCaption"),
        PageBreak(),
    ]

    seed_means = {
        algo: [float(row["mean_reward"]) for row in seed_rows if row["algo"] == algo]
        for algo in ALGORITHMS
    }
    seed_table = [
        [NAMES[algo], ", ".join(fmt(value) for value in seed_means[algo]),
         fmt(statistics.mean(seed_means[algo])), fmt(statistics.stdev(seed_means[algo]))]
        for algo in ALGORITHMS
    ]
    story += [
        Paragraph("8. Seed check, limitations and conclusion", styles["ReportH1"]),
        story_paragraph(
            "I retrained the selected settings with two extra training seeds. Each checkpoint "
            "was evaluated on 100 unseen starts. This shows whether the selected result "
            "survives a different initialization, but it does not test every hyperparameter "
            "setting on multiple seeds.",
            styles,
        ),
        pdf_table(["Algorithm", "Task return, seeds 0/1/2", "Mean", "SD"],
                  seed_table, [1.0 * inch, 3.1 * inch, 0.9 * inch, 0.8 * inch]),
        Spacer(1, 8),
        Paragraph("Limitations", styles["ReportH2"]),
    ]
    limitations = [
        "The classroom, learner gaps, patience and power cuts are simulated; no real student, sensor or school data was used.",
        "The scripted tutor still beat the learned policies. DQN fell from 47.7 in normal starts to 20.0 in stress and kept 1.7 learners on average.",
        "Sampled PPO, A2C and REINFORCE often let the battery die. That is a real weakness in these trained policies, not something to hide.",
        "Each sweep setting had one training seed. The extra-seed check covers only selected configurations.",
        "Final budgets differed: 30,000 frames for DQN and 150,000 for policy-gradient models.",
        "Sensor sources are proposed integration ideas; noise and real collection cadence are not modelled.",
    ]
    for limitation in limitations:
        story.append(story_paragraph(f"- {limitation}", styles))
    story += [
        Paragraph("Conclusion", styles["ReportH2"]),
        story_paragraph(
            "The simulation is a sequential RL task with persistent state, delayed costs and "
            "measurable outcomes. DQN learned the strongest policy in this study, but a simple "
            "scripted rule was still better and DQN weakened in the stress test. I would next "
            "work on battery management, use more seeds and add observation noise before "
            "considering a real classroom test.",
            styles,
        ),
        Paragraph("References", styles["ReportH2"]),
    ]
    references = [
        "Africa-Press / Eye Radio. (2025, February 7). Juba schools see low enrollment rate on reopening weeks. https://www.africa-press.net/south-sudan/all-news/juba-schools-see-low-enrollment-rate-on-reopening-weeks",
        "Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. Nature, 518, 529-533. https://doi.org/10.1038/nature14236",
        "Mnih, V., et al. (2016). Asynchronous methods for deep reinforcement learning. Proceedings of ICML, 48, 1928-1937.",
        "Ng, A. Y., Harada, D., & Russell, S. (1999). Policy invariance under reward transformations. Proceedings of ICML, 278-287.",
        "Schulman, J., et al. (2017). Proximal policy optimization algorithms. arXiv:1707.06347. https://arxiv.org/abs/1707.06347",
        "Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. Machine Learning, 8, 229-256.",
        "TorchRL contributors. TorchRL documentation. https://docs.pytorch.org/rl/stable/",
    ]
    for reference in references:
        story.append(story_paragraph(reference, styles, "ReportSmall"))

    doc.build(story, onFirstPage=add_page_footer, onLaterPages=add_page_footer)
    return OUT / "Mission_Based_RL_Report.pdf"


def main():
    eval_rows = read_rows(ROOT / "logs" / "final_evaluation.csv")
    convergence_rows = read_rows(ROOT / "logs" / "convergence.csv")
    seed_rows = read_rows(ROOT / "logs" / "seed_study.csv")
    word_path = make_docx(eval_rows, convergence_rows, seed_rows)
    pdf_path = make_pdf(eval_rows, convergence_rows, seed_rows)
    print(f"Created {word_path}")
    print(f"Created {pdf_path}")


if __name__ == "__main__":
    main()
