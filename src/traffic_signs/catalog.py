"""Readable names, groups and meanings for the 42 sign classes."""
from dataclasses import dataclass

PROHIBITORY, MANDATORY, PRIORITY, WARNING, INFORMATION = (
    "Prohibitory", "Mandatory", "Priority", "Warning", "Information",
)
GROUPS = (PROHIBITORY, MANDATORY, PRIORITY, WARNING, INFORMATION)


@dataclass(frozen=True)
class Sign:
    label: int  # class id in the dataset and in every model
    key: str  # class name in the dataset
    name: str
    group: str
    meaning: str


# In label order, matching data.yaml.
SIGNS = tuple(
    Sign(i, *row)
    for i, row in enumerate([
        ("PedestrianCrossing", "Pedestrian crossing", INFORMATION, "A pedestrian crossing is here."),
        ("NoLeftTurn", "No left turn", PROHIBITORY, "Turning left is not allowed."),
        ("NoRightTurn", "No right turn", PROHIBITORY, "Turning right is not allowed."),
        ("NoUTurn", "No U-turn", PROHIBITORY, "Making a U-turn is not allowed."),
        ("NoEntry", "No entry", PROHIBITORY, "Vehicles may not enter from this side."),
        ("SpeedLimit20km_h", "Speed limit 20 km/h", PROHIBITORY, "Do not drive faster than 20 km/h."),
        ("NoParkingOnEvenDays", "No parking on even days", PROHIBITORY, "Parking is not allowed on even dates."),
        ("NoParking", "No parking", PROHIBITORY, "Parking is not allowed."),
        ("NoStopping", "No stopping", PROHIBITORY, "Stopping and parking are not allowed."),
        ("NoOvertaking", "No overtaking", PROHIBITORY, "Overtaking other vehicles is not allowed."),
        ("SpeedLimit40km_h", "Speed limit 40 km/h", PROHIBITORY, "Do not drive faster than 40 km/h."),
        ("SpeedLimit90km_h", "Speed limit 90 km/h", PROHIBITORY, "Do not drive faster than 90 km/h."),
        ("KeepRight", "Keep right", MANDATORY, "Pass on the right side."),
        ("SpeedLimit60km_h", "Speed limit 60 km/h", PROHIBITORY, "Do not drive faster than 60 km/h."),
        ("NoParkingOnOddDays", "No parking on odd days", PROHIBITORY, "Parking is not allowed on odd dates."),
        ("TurnRightAhead", "Turn right ahead", MANDATORY, "You must turn right ahead."),
        ("CurveToTheLeft", "Curve to the left", WARNING, "The road bends to the left."),
        ("RoadHump", "Road hump", WARNING, "A hump in the road is ahead."),
        ("RailwayCrossingWithoutGates", "Railway crossing without gates", WARNING, "A railway crossing with no gates is ahead."),
        ("OneWayStreet", "One-way street", INFORMATION, "Traffic goes in one direction only."),
        ("NoHorn", "No horn", PROHIBITORY, "Using the horn is not allowed."),
        ("SlowDown", "Slow down", MANDATORY, "Reduce your speed."),
        ("Stop", "Stop", PRIORITY, "Stop completely, then give way."),
        ("GiveWayAtRoundabout", "Give way at roundabout", PRIORITY, "Give way to traffic on the roundabout."),
        ("PriorityIntersection", "Priority intersection", WARNING, "An intersection where you have priority is ahead."),
        ("GiveWayAtIntersection", "Give way at intersection", PRIORITY, "Give way to traffic at the intersection."),
        ("RoadJunctionOnTheLeft", "Road junction on the left", WARNING, "A side road joins from the left."),
        ("RoadJunctionOnTheRight", "Road junction on the right", WARNING, "A side road joins from the right."),
        ("StaggeredJunctionRightTurnFirst", "Staggered junction, right first", WARNING, "Side roads join from the right, then the left."),
        ("StaggeredJunctionLeftTurnFirst", "Staggered junction, left first", WARNING, "Side roads join from the left, then the right."),
        ("RoadNarrowsOnTheBothSides", "Road narrows on both sides", WARNING, "The road gets narrower on both sides."),
        ("RoadNarrowsOnTheRight", "Road narrows on the right", WARNING, "The road gets narrower on the right."),
        ("RoadNarrowsOnTheLeft", "Road narrows on the left", WARNING, "The road gets narrower on the left."),
        ("ChildrenCrossing", "Children crossing", WARNING, "Children may cross the road ahead."),
        ("PedestrianCrossingWarning", "Pedestrian crossing ahead", WARNING, "A pedestrian crossing is ahead."),
        ("TrafficLightsAhead", "Traffic lights ahead", WARNING, "Traffic lights are ahead."),
        ("NoTrucks", "No trucks", PROHIBITORY, "Trucks may not enter."),
        ("OtherDanger", "Other danger", WARNING, "A danger without its own sign is ahead."),
        ("CrossRoad", "Crossroads", WARNING, "A crossroads is ahead."),
        ("SpeedLimit30km_h", "Speed limit 30 km/h", PROHIBITORY, "Do not drive faster than 30 km/h."),
        ("CurveToTheRight", "Curve to the right", WARNING, "The road bends to the right."),
        ("RoundAboutAhead", "Roundabout ahead", WARNING, "A roundabout is ahead."),
    ])
)
BY_KEY = {sign.key: sign for sign in SIGNS}
