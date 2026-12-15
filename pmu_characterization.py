#!/usr/bin/env python3
"""Characterize an RF energy-harvesting IC with a Keithley 2425 and R&S SMC100A.

The script sweeps the Keithley SMU source voltage from 250 mV to 2 V while
measuring voltage and current as the SMC100A steps through each frequency and
power combination. Current measurements use 10 power-line cycles (PLC) and
auto-zero for higher accuracy; allow a long run time for the default sweep.

By default, the script sweeps 850-950 MHz and 2450-2550 MHz in 1 MHz steps,
with input power swept from -20 to +10 dBm in 1 dB steps. Both endpoints are
included, and each range must be evenly divisible by its step.

Example:
    python pmu_characterization.py --smu-resource ASRL7::INSTR \\
        --smc-resource TCPIP0::192.168.1.100::inst0::INSTR \\
        --ic-name "harvester IC" --metadata operator "Jane Doe" \\
        --metadata lot A123 --output characterization.csv

Use --help for all instrument, sweep, and output options. The output CSV
contains frequency, power, SMU source voltage, measured voltage, and measured
current for every point, with sweep and instrument metadata written by
kul.data.save_csv.

This program is free software: you can redistribute it and/or modify it under
the terms of the GNU General Public License version 3 as published by the Free
Software Foundation. This program is distributed in the hope that it will be
useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
"""

import argparse
import math
import time
from contextlib import ExitStack

import kul.data
import kul.inst
import pandas as pd


CSV_SAVE_INTERVAL = 10
CSV_COLUMNS = [
    "frequency_Hz",
    "power_dBm",
    "source_voltage_V",
    "voltage_V",
    "current_A",
]


def save_measurements(
    records: list[dict[str, float]],
    metadata: dict,
    output: str,
) -> pd.DataFrame:
    """Save the current measurement records to CSV and return them as a DataFrame."""
    data = pd.DataFrame(records, columns=CSV_COLUMNS)
    kul.data.save_csv(data, metadata, output)
    return data


def build_sweep(start: float, stop: float, step: float, name: str) -> list[float]:
    """Build an inclusive sweep and reject ranges that cannot land on the stop."""
    if step <= 0:
        raise ValueError(f"{name} step must be greater than zero.")
    if stop < start:
        raise ValueError(f"{name} stop must be greater than or equal to start.")

    interval_count = (stop - start) / step
    rounded_interval_count = round(interval_count)
    if not math.isclose(interval_count, rounded_interval_count, rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"{name} range must be evenly divisible by its step.")

    return [
        start + index * step
        for index in range(rounded_interval_count + 1)
    ]


def configure_smu(
    smu: kul.inst.K2425,
    current_compliance_a: float,
    source_voltage_v: float,
) -> None:
    """Configure the Keithley 2425 source and accurate V/I readings."""
    smu.reset()
    smu.write("*cls")
    smu.write(":source:function voltage")
    smu.write(":source:voltage:mode fixed")
    smu.write(":source:voltage:range 2")
    smu.write(f":source:voltage:level {source_voltage_v}")
    smu.write(f":sense:current:protection:level {current_compliance_a}")

    # Concurrent sensing records the DUT voltage as well as its current.
    smu.write(":sense:function:concurrent on")
    smu.write(':sense:function:on "voltage"')
    smu.write(':sense:function:on "current"')
    smu.write(":sense:voltage:nplcycles 10")
    smu.write(":sense:current:nplcycles 10")
    smu.write(":sense:voltage:range:auto on")
    smu.write(":sense:current:range:auto on")
    smu.write(":system:azero:state on")
    smu.write(":format:elements voltage,current")
    smu.query("*opc?")


def configure_generator(generator: kul.inst.SMC100A):
    """Set up the SMC100A for fixed-frequency, fixed-power SCPI point control."""
    generator.write(":output:state off")
    generator.write(":source:frequency:mode cw")
    generator.write(":source:power:mode cw")
    generator.query("*opc?")


def read_voltage_current(smu: kul.inst.K2425) -> tuple[float, float]:
    """Trigger one high-accuracy reading and return its voltage and current."""
    response = smu.query(":read?")
    values = [float(value) for value in response.split(",")]
    if len(values) != 2:
        raise RuntimeError(
            "Expected voltage and current from the SMU, "
            f"but received {response!r}."
        )
    return values[0], values[1]


def create_argument_parser() -> argparse.ArgumentParser:
    """Create the command-line parser and document sweep units and defaults."""
    parser = argparse.ArgumentParser(
        description=(
            "Sweep an R&S SMC100A signal generator while a Keithley 2425 "
            "sweeps its source voltage and measures the energy-harvesting IC."
        ),
        epilog=(
            "Frequency ranges are given in MHz and may be repeated. "
            "For example: --frequency-range 860 880 --frequency-range 915 930. "
            "Add metadata with repeated pairs, e.g. "
            "--metadata operator \"Jane Doe\" --metadata lot A123."
        ),
    )
    parser.add_argument(
        "--smu-resource",
        required=True,
        help="VISA resource string for the Keithley 2425, e.g. ASRL7::INSTR.",
    )
    parser.add_argument(
        "--smc-resource",
        required=True,
        help=(
            "VISA resource string for the SMC100A, e.g. "
            "TCPIP0::192.168.1.100::inst0::INSTR."
        ),
    )
    parser.add_argument(
        "--frequency-range",
        action="append",
        nargs=2,
        type=float,
        metavar=("START_MHZ", "STOP_MHZ"),
        help=(
            "Frequency range in MHz; repeat for multiple bands. "
            "Defaults to 850 950 and 2450 2550 MHz."
        ),
    )
    parser.add_argument(
        "--frequency-step",
        type=float,
        default=1.0,
        metavar="MHZ",
        help="Frequency step in MHz (default: 1).",
    )
    parser.add_argument(
        "--power-start",
        type=float,
        default=-20.0,
        metavar="DBM",
        help="Start input power in dBm (default: -20).",
    )
    parser.add_argument(
        "--power-stop",
        type=float,
        default=0.0,
        metavar="DBM",
        help="Stop input power in dBm (default: 10).",
    )
    parser.add_argument(
        "--power-step",
        type=float,
        default=1.0,
        metavar="DB",
        help="Input-power step in dB (default: 1).",
    )
    parser.add_argument(
        "--smu-voltage-start",
        type=float,
        default=0.25,
        metavar="VOLTS",
        help="Starting SMU source voltage in volts (default: 0.25).",
    )
    parser.add_argument(
        "--smu-voltage-stop",
        type=float,
        default=2.0,
        metavar="VOLTS",
        help="Ending SMU source voltage in volts (default: 2).",
    )
    parser.add_argument(
        "--smu-voltage-step",
        type=float,
        default=0.25,
        metavar="VOLTS",
        help="SMU source-voltage step in volts (default: 0.25).",
    )
    parser.add_argument(
        "--settling-time",
        type=float,
        default=1.0,
        metavar="SECONDS",
        help="Wait after setting each RF point before measuring (default: 1).",
    )
    parser.add_argument(
        "--current-compliance",
        type=float,
        default=0.001,
        metavar="AMPS",
        help="SMU current compliance in amperes (default: 0.01).",
    )
    parser.add_argument(
        "--ic-name",
        default="unspecified",
        help="Energy-harvesting IC being characterized (default: unspecified).",
    )
    parser.add_argument(
        "--metadata",
        action="append",
        nargs=2,
        metavar=("KEY", "VALUE"),
        help=(
            "Additional CSV metadata as a key/value pair; repeat for each "
            "pair."
        ),
    )
    parser.add_argument(
        "--output",
        default="pmu_characterization.csv",
        metavar="CSV",
        help="Output CSV path (default: pmu_characterization.csv).",
    )
    return parser


def main() -> None:
    """Run the source-voltage and RF sweeps and save measurements with metadata."""
    parser = create_argument_parser()
    args = parser.parse_args()

    if args.settling_time < 0:
        parser.error("--settling-time must be zero or greater.")
    if args.current_compliance <= 0:
        parser.error("--current-compliance must be greater than zero.")

    additional_metadata = args.metadata or []
    additional_metadata_keys = [key for key, _ in additional_metadata]
    if len(additional_metadata_keys) != len(set(additional_metadata_keys)):
        parser.error("Additional metadata keys must be unique.")

    reserved_metadata_keys = {
        "energy_harvesting_ic",
        "smu_instrument",
        "signal_generator",
        "frequency_ranges_MHz",
        "frequency_step_MHz",
        "power_range_dBm",
        "source_voltage_range_V",
        "current_compliance_A",
        "measurement_nplc",
        "auto_zero",
        "settling_time_s",
    }
    conflicting_keys = sorted(set(additional_metadata_keys) & reserved_metadata_keys)
    if conflicting_keys:
        parser.error(
            "Additional metadata cannot replace built-in metadata: "
            + ", ".join(conflicting_keys)
        )

    frequency_ranges_mhz = args.frequency_range or [(850.0, 950.0), (2450.0, 2550.0)]
    try:
        frequency_sweeps = [
            build_sweep(start, stop, args.frequency_step, "Frequency")
            for start, stop in frequency_ranges_mhz
        ]
        power_sweep = build_sweep(
            args.power_start,
            args.power_stop,
            args.power_step,
            "Power",
        )
        smu_voltage_sweep = build_sweep(
            args.smu_voltage_start,
            args.smu_voltage_stop,
            args.smu_voltage_step,
            "SMU voltage",
        )
    except ValueError as error:
        parser.error(str(error))

    if any(abs(voltage_v) > 2.0 for voltage_v in smu_voltage_sweep):
        parser.error("SMU voltage sweep values must be between -2 V and 2 V.")

    records: list[dict[str, float]] = []
    with ExitStack() as cleanup:
        smu = kul.inst.K2425(args.smu_resource, "")
        cleanup.callback(smu.write, ":output:state off")
        smu.visa_interface.timeout = 120000
        smu_idn = smu.query("*idn?")
        smu.idn = smu_idn
        configure_smu(smu, args.current_compliance, smu_voltage_sweep[0])

        generator = kul.inst.SMC100A(args.smc_resource, "")
        generator_idn = generator.query("*idn?")
        generator.idn = generator_idn 
        configure_generator(generator)
        cleanup.callback(generator.write, ":output:state off")

        metadata = {
            "energy_harvesting_ic": args.ic_name,
            "smu_instrument": smu_idn,
            "signal_generator": generator_idn,
            "frequency_ranges_MHz": [
                {"start": start, "stop": stop}
                for start, stop in frequency_ranges_mhz
            ],
            "frequency_step_MHz": args.frequency_step,
            "power_range_dBm": {
                "start": args.power_start,
                "stop": args.power_stop,
                "step": args.power_step,
            },
            "source_voltage_range_V": {
                "start": args.smu_voltage_start,
                "stop": args.smu_voltage_stop,
                "step": args.smu_voltage_step,
            },
            "current_compliance_A": args.current_compliance,
            "measurement_nplc": 10,
            "auto_zero": True,
            "settling_time_s": args.settling_time,
        }
        metadata.update(additional_metadata)

        # Enable the SMU only after both instruments are configured.
        smu.write(":output:state on")
        smu.query("*opc?")

        last_saved_count = 0
        try:
            for frequency_sweep_mhz in frequency_sweeps:
                for frequency_mhz in frequency_sweep_mhz:
                    frequency_hz = frequency_mhz * 1e6
                    for power_dbm in power_sweep:
                        generator.write(f":source:frequency {frequency_hz}")
                        generator.write(
                            ":source:power:level:immediate:amplitude "
                            f"{power_dbm}"
                        )
                        generator.query("*opc?")
                        generator.write(":output:state on")
                        for source_voltage_v in smu_voltage_sweep:
                            smu.write(
                                f":source:voltage:level {source_voltage_v}"
                            )
                            smu.query("*opc?")
                            time.sleep(args.settling_time)

                            voltage_v, current_a = read_voltage_current(smu)
                            records.append(
                                {
                                    "frequency_Hz": frequency_hz,
                                    "power_dBm": power_dbm,
                                    "source_voltage_V": source_voltage_v,
                                    "voltage_V": voltage_v,
                                    "current_A": current_a,
                                }
                            )
                            print(
                                f"{frequency_mhz:g} MHz, {power_dbm:g} dBm, "
                                f"SMU {source_voltage_v:g} V: "
                                f"{voltage_v:.8g} V, {current_a:.8g} A"
                            )

                            if len(records) % CSV_SAVE_INTERVAL == 0:
                                save_measurements(records, metadata, args.output)
                                last_saved_count = len(records)
                                print(
                                    f"Saved {len(records)} measurement points "
                                    f"to {args.output}"
                                )
        finally:
            if len(records) > last_saved_count:
                save_measurements(records, metadata, args.output)

    data = pd.DataFrame(records, columns=CSV_COLUMNS)
    print(f"Completed {len(data)} measurement points in {args.output}")


if __name__ == "__main__":
    main()
