RECYCLING_GUIDE = {
    "cardboard": {
        "action": "Recycle",
        "instructions": "Flatten cardboard boxes. Keep them clean and dry before placing them in paper recycling."
    },
    "glass": {
        "action": "Reuse or recycle",
        "instructions": "Reuse glass containers when possible. Otherwise, follow your local glass collection and recycling rules."
    },
    "metal": {
        "action": "Recycle",
        "instructions": "Empty and rinse metal cans or containers. Place them in an accepted metal recycling collection."
    },
    "paper": {
        "action": "Recycle",
        "instructions": "Keep paper clean and dry. Separate contaminated paper because it may not be recyclable."
    },
    "plastic": {
        "action": "Check local recycling rules",
        "instructions": "Empty and rinse plastic containers. Check the recycling symbol and whether your local facility accepts that plastic type."
    },
    "trash": {
        "action": "Dispose as residual waste",
        "instructions": "Place non-recyclable waste in the appropriate residual-waste bin. Check whether any components can be separated for recycling."
    }
}


def get_recycling_recommendation(predicted_class):
    waste_class = predicted_class.lower().strip()

    if waste_class not in RECYCLING_GUIDE:
        return {
            "action": "Unknown category",
            "instructions": "Please check the predicted category manually."
        }

    return RECYCLING_GUIDE[waste_class]


if __name__ == "__main__":
    for category in RECYCLING_GUIDE:
        recommendation = get_recycling_recommendation(category)
        print(f"\nCategory: {category}")
        print(f"Action: {recommendation['action']}")
        print(f"Instructions: {recommendation['instructions']}")
