"""Rerank frames in selected moments using interaction and pose cues."""

import numpy as np


# BEGIN EMBEDDED CODE
def gesture_frames(data, score, scene, selected):
    """Keep the chosen scenes and their budgets fixed when picking representatives."""
    candidates = scene[scene.isin(selected)]
    if candidates.empty:
        return candidates.index
    rows = data.loc[candidates.index]
    gist = rows.gist.str.lower()
    actions = (
        rows.Caption.str.lower().str.findall(r'"action"\s*:\s*"([^"]+)"').str.join(" ")
    )
    # Mention of another person in an action describes an interaction.
    # Simply having several people in the picture is weaker evidence.
    partner = actions.str.contains(
        r"\b(?:friends?|famil(?:ies|y)|classmates?|colleagues?|teammates?|guests?|"
        r"partners?|team|group|parents?|siblings?|mother|father|brother|sister|sons?|"
        r"daughters?|kids?|children|child|grand\w+|aunt|uncle|cousins?|dad|mom|mum|"
        r"couple|wife|husband|bride|groom|graduates?|teachers?|each other|one another)\b"
    )
    # The existing quality features penalize 'tilted' even when the subject
    # leans or tilts their head. Keep that penalty on actual camera defects.
    framing = (
        r"(?:horizon|photo|shot|image|frame|view|camera|picture|lens|composition|"
        r"phone|selfie|photograph)"
    )
    defect = (gist + " " + rows.title.str.lower()).str.contains(
        rf"\b{framing} (?:slightly |a little |is |appears )*(?:tilt|angled|slant|crook)"
        rf"|\b(?:tilted|angled|slanted|crooked) {framing}\b"
    )
    pose = gist.str.contains("<human", regex=False) & gist.str.contains(
        r"\b(?:his|her|the|a|an|their|one|both) (?!little |bit )[a-z-]+ "
        r"(?:is |are |slightly )?(?:tilt\w*|angled)\b"
        r"|\bleaning (?:in\b|forward|closer|back|toward\w*|together)"
    )
    evidence = (partner | pose) & ~defect
    adjusted = score.loc[candidates.index] + 2.0 * evidence
    return adjusted.groupby(candidates, sort=False).idxmax().to_numpy(dtype=np.intp)
