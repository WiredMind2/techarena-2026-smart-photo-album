"""Within-burst cues for albums with mostly distinct titles."""

import numpy as np
import pandas as pd


# BEGIN EMBEDDED CODE
def moment_cues(t):
    """Give more weight to cues in the title than to those in the description alone."""
    txt = t.text.str.lower()
    title = t.title.str.lower()
    feat = {
        "milestone": r"\btoast(?:ing)?\b|\bmedals?\b|cake|bouquet|diploma|trophy|sparklers?|candles?|victory|scor(?:es|ing) (?:the|a) goal|finish line|fireworks?|first dance|\b(?:exchange|exchanging|exchanged|cutting|blowing out|high.five|kissing|kiss|embrac\w+|speech|champagne)\b|prize|cork|unwrapp|confetti|\bhugs?\b|newlywed|winner|toasting|gifts?|presents?|summit|\brings\b",
        "portrait": r"posing|pose|portrait|selfie|group photo|look(?:s|ing)? (?:straight |directly )?(?:at|toward) (?:the )?(?:camera|lens)|fac(?:es|ing) (?:the )?(?:camera|lens)|looking up and|grins? at|arms? (?:around|round|over) (?:his|one|her|each)|side by side|cheek to cheek|for a photo|family photo|kiss|hug|embrac|holds? hands|holding hands|hand in hand",
        "act": r"\bpoint(?:s|ing)?\b|fl(?:ies|ying)|throws?|thrown|throwing|jump(?:s|ing)?|bow(?:s|ing)\b|kick(?:s|ing)?|sing(?:s|ing)\b|burst(?:s|ing)?|clap|applau|giggling|high.fiv|sliding|leap|mid.air|perform|splash|spray|\bfall(?:s|ing)\b|danc(?:e|ing)|spin(?:s|ning)|folds|waving|blow(?:s|ing)?|light(?:s|ing) up|handing|wip(?:e|ing)|blown|flashes|pulling a face|raising|clink|toss|pop\b|catches|swinging|mid.spin|mid.jump|sways?|swaying",
        "drama": r"sunrise|sunset|last light|golden|dusk|dawn|silhouett|rainbow|firework|sparkl|burst|glow|spotlight|beam of|beam[s]? of light|lit by|reflect(?:ing|ed)|reflection|bright|rays? of|glitter|skyline|panoram|lights?|flakes|mist|clouds|fire|mountain|horizon|splash|snow|illuminat|colou?rful",
        "scene": r"crowd|choir|stage|spotlight|singer|orchestra|performance|music|singing|performer|theatr|dance floor|microphone|saxophone|solo|guitar|band\b|show|concert|marching|costume|flags?|audience|parade|bonfire|lanterns|festival|player|sleigh|carriage|skater|dancer",
        "incidental": r"in (?:the|his|her) (?:palm|hand)|sign|paper|bottles?|coffee|snack|menu|case|fence|building|notice|queue|doorway|mirror|receipt|corner|table|ticket|bench|chair|bag|map|poster|cover|plate|passer|lobby|meal|shoes|wallet|label|bill\b|station|bowl|carpet|café|cup|screen",
        "bad": r"\bblur\w*|thumb (?:over|across|in the)|blocking|blocks? the |half.hidden|overexpos|obscur|cut(?:s|ting)? (?:off|across)|obstruct|slanted|smear|flare|blown out|blinking|blink\b|streak|covers|off.centre|crooked|dark frame|out of (?:focus|frame)|shak(?:y|e)|glare|shuts? (?:his|her) eyes|tilted|distract|partial|partly|straps?|cropp|covers? the lens|off to the|through the glass|camera shake|eyes? (?:half )?closed",
        "deriv": r"closer|clos(?:e.up|e shot)|zoom|wider|lower|higher|further|farther|slight|overhead|from behind|turned away|turning away|back of|top of|edge|background|cropped|corner|halfway|cut off|out of frame|out of focus|only|just |from|underneath|tilt|tight|angle|still |empty",
        "face": r"laugh|beaming|joking|delight|grin|mischiev|ecstatic|joy|smil|proud|cheer|excited|gigg|happy|playful|elat|silly|smirk",
    }
    return pd.DataFrame(
        {
            k: 0.7 * txt.str.contains(v) + 0.3 * title.str.contains(v)
            for k, v in feat.items()
        }
    )


def burst_adjustment(t, score, scene):
    """Prefer strong moments locally, then adjust the score of the entire burst."""
    a = moment_cues(t)
    moment = (
        0.95 * a.milestone
        + 0.8 * a.portrait
        + 0.55 * a.act
        + 0.5 * a.drama
        + 0.5 * a.scene
        - 0.25 * a.incidental
        - 1.35 * a.bad
        - 0.45 * a.deriv
        + 0.45 * a.face
    )
    strength = 0.45
    centered = moment - moment.groupby(scene).transform("mean")
    local = score + strength * centered
    # Longer bursts are more likely to contain a highlight. Taking their maximum
    # also favors outliers, so discount part of the spread across the photos.
    bursts = local.groupby(scene)
    size = bursts.transform("size")
    spread = bursts.transform("std").fillna(0)
    return local + strength * (np.log(size) - spread)
