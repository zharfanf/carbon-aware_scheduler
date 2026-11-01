def calculate_emissions(job, start_time, carbon_intensity):
    """
    Calculate estimated CO2 emissions in grams.

    job["power"] is in kW.
    Each carbon-intensity entry is in gCO2/kWh.
    Each time step represents one hour.
    """

    total_emissions = 0.0

    for hour in range(start_time, start_time + job["runtime"]):
        energy = job["power"]  # kWh for one hour
        total_emissions += energy * carbon_intensity[hour]

    return total_emissions


def average_carbon_intensity(job, start_time, carbon_intensity):
    """
    Average carbon intensity over the entire execution window.
    """

    values = []

    for hour in range(start_time, start_time + job["runtime"]):
        values.append(carbon_intensity[hour])

    return sum(values) / len(values)


def fifo_schedule(job, carbon_intensity):
    """
    Immediate execution.
    """

    start_time = job["arrival"]

    emissions = calculate_emissions(
        job,
        start_time,
        carbon_intensity
    )

    return start_time, emissions


def threshold_schedule(job, carbon_intensity, threshold=300):
    """
    Select the earliest feasible execution window whose
    average carbon intensity is <= threshold.

    If no such window exists, execute at the latest feasible
    start time to avoid missing the deadline.
    """

    earliest_start = job["arrival"]
    latest_start = job["deadline"] - job["runtime"]

    for start_time in range(earliest_start, latest_start + 1):

        avg_ci = average_carbon_intensity(
            job,
            start_time,
            carbon_intensity
        )

        if avg_ci <= threshold:
            emissions = calculate_emissions(
                job,
                start_time,
                carbon_intensity
            )

            return start_time, emissions

    # No sufficiently clean window was found.
    # Run at the latest possible time.
    start_time = latest_start

    emissions = calculate_emissions(
        job,
        start_time,
        carbon_intensity
    )

    return start_time, emissions


def carbon_min_schedule(job, carbon_intensity):
    """
    Search all feasible execution windows and select
    the one with minimum estimated emissions.
    """

    earliest_start = job["arrival"]
    latest_start = job["deadline"] - job["runtime"]

    best_start = earliest_start
    best_emissions = float("inf")

    for start_time in range(earliest_start, latest_start + 1):

        emissions = calculate_emissions(
            job,
            start_time,
            carbon_intensity
        )

        if emissions < best_emissions:
            best_emissions = emissions
            best_start = start_time

    return best_start, best_emissions