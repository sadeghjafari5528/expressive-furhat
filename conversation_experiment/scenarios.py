"""English scenario content, separate from the conversation and detector prompts."""

from dataclasses import dataclass

from conversation_experiment.tagset import EMOTIONS, validate_label


@dataclass(frozen=True)
class Scenario:
    emotion: str
    cover_story: str
    narrative_instructions: str
    opening_line: str
    turn_plan: tuple[str, ...]
    fallback_lines: tuple[str, str]
    max_turns: int


SCENARIOS = {
    "Disappointment": Scenario(
        "Disappointment", "Chat with the robot about a local activity.",
        "Explore a small blocked plan: a promised craft workshop is postponed. "
        "Build an expectation before revealing the change; keep it hypothetical and mild.",
        "Let's imagine a craft workshop at the library. What would you like to make?",
        ("They planned a table full of colorful paper. What would you choose?",
         "The workshop was meant to happen this Saturday. Would that fit your plans?",
         "The library says the workshop has been postponed. The room is needed for something else.",
         "The new date is not on the schedule yet. What might you do instead?"),
        ("You had already picked out a project for Saturday. What would you do with that idea?",
         "There is still a shelf of craft books at the library. Would you look there?"), 6),
    "Disgust": Scenario(
        "Disgust", "Chat with the robot about a snack.",
        "Discuss a mildly unappetising imagined snack, using a mismatch in texture and smell. "
        "Do not suggest eating unsafe food or use graphic descriptions.",
        "Let's imagine trying a new snack. Which flavors do you usually pick?",
        ("A cafe has a new sandwich on its menu. What would you put in one?",
         "This one has cucumber and a creamy sauce. Would you try that combination?",
         "The cucumber is rather soggy, and the sauce smells strongly of onions. Would you still pick it?",
         "The bread has gone a little soft too. What would you choose instead?"),
        ("The sauce has a rather sticky texture. Would you leave it on the plate?",
         "A crisp apple is also on the menu. Would you choose that?"), 6),
    "Confusion": Scenario(
        "Confusion", "Chat with the robot about a schedule.",
        "Present a small schedule mix-up with two conflicting times. Invite the participant "
        "to resolve the ambiguity, then clarify that the schedule is imagined.",
        "Let's look at a made-up schedule for a garden visit. When would you usually go?",
        ("The first note says the visit starts at ten. Is that a useful time?",
         "The next note says the gate opens at eleven. Which note would you check first?",
         "Both notes say they describe the same visit. Which time should we follow?",
         "There is no date on either note. What detail would you ask for?"),
        ("A third note just says to come after the gate opens. Does that settle the time?",
         "We could check a fresh schedule before making a plan. Where would you look?"), 6),
    "Neutral": Scenario(
        "Neutral", "Chat with the robot about a daily schedule.",
        "Keep the exchange factual and low-arousal, discussing the order and timing of routine activities.",
        "Let's talk about a simple daily schedule. What time do you usually start your day?",
        ("What is usually the first item on your schedule?",
         "Do you prefer to plan activities by the hour or by the day?",
         "Where would you put a short walk on the schedule?",
         "What activity would come after the walk?"),
        ("Would you write the schedule on paper or use a calendar?",
         "Which day would you use for this schedule?"), 6),
    "Contentment": Scenario(
        "Contentment", "Chat with the robot about a leisure activity.",
        "Build a gentle scene of a comfortable, unhurried hobby and small satisfying details.",
        "Let's imagine a quiet afternoon. What hobby would you choose?",
        ("There is plenty of time to get started. Where would you sit?",
         "Your materials are ready on the table. What would you make or do?",
         "The light is soft and everything is going at an easy pace. What would you add?",
         "There is time for a short break with a warm drink. What would you choose?"),
        ("The rest of the afternoon is open. Would you continue your hobby?",
         "You can leave everything ready for another day. What would you keep nearby?"), 6),
    "Joy": Scenario(
        "Joy", "Chat with the robot about a small activity.",
        "Build a playful imagined hobby event with a small positive achievement and shared celebration.",
        "Let's imagine a hobby fair. What would you like to try there?",
        ("There are tables for games, crafts and music. Which would you visit first?",
         "You get to make a colorful badge at your table. What would be on it?",
         "Your badge is chosen for the fair's display. What would you show everyone?",
         "There is a little celebration with music at the end. What would you pick to play?"),
        ("Visitors can take home a copy of your badge design. Who would you show it to?",
         "Next time you can pick the theme for the table. What would you choose?"), 6),
    "Surprise": Scenario(
        "Surprise", "Chat with the robot about a small package.",
        "Set up an ordinary imagined package and gently violate the expectation with an unexpected "
        "but harmless pop-up paper bird; make clear the story is imaginary.",
        "Let's imagine a small package on a table. What might be inside?",
        ("The box is light and wrapped in plain paper. What is your first guess?",
         "There is no label on the box. Would you open it slowly or quickly?",
         "When it opens, a paper bird pops up on a spring. What would you do next?",
         "The bird has a tiny map printed on its wings. Where might the map lead?"),
        ("The map points to a shelf of books. What might be on that shelf?",
         "Inside the box there is also a blank card. What would you draw on it?"), 6),
}


def get_scenario(emotion: str | None) -> Scenario | None:
    return None if emotion is None else SCENARIOS[validate_label(emotion)]


def counterbalanced_order(participant_index: int) -> list[str]:
    """Cyclic Latin-square order; consecutive indices balance each position."""
    offset = participant_index % len(EMOTIONS)
    return list(EMOTIONS[offset:] + EMOTIONS[:offset])
