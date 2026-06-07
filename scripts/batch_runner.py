import os
import json
import time
import argparse
import numpy as np
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.utils import calculate_user_position_cr3bp
from core.evaluation import ObjectiveEvaluator, halo_orbits
from core.optimizer import ParticleSwarmOptimizer

def generate_grid(lat_range, lon_range, lat_steps=5, lon_steps=5):
    """Generates a grid of user positions on the lunar surface."""
    # first check if min is larger than max in lat (throw error not possible)
    if lat_range[0] > lat_range[1]:
        raise ValueError("Minimum latitude cannot be greater than maximum latitude.")
    
    lats = np.linspace(lat_range[0], lat_range[1], lat_steps, endpoint=True)

    # first check if min is larger than max in lon (100, -100) should go 100-180 and -100 to -180 for longitude
    if lon_range[0] > lon_range[1]:
        lons = np.concatenate((
            np.linspace(lon_range[0], 180, lon_steps//2, endpoint=False),
            np.linspace(-180, lon_range[1], lon_steps//2, endpoint=True)
        ))
    else:
        lons = np.linspace(lon_range[0], lon_range[1], lon_steps)
    
    # calculate grid in cr3bp
    grid = [calculate_user_position_cr3bp(lat, lon) for lat in lats for lon in lons]
    print(f"Generated grid with {len(grid)} user positions.")
    return grid

def main():
    # define output directory
    RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")

    # define the user grid (lunar farside)
    lat_range = (-50, 50)  # from -50 to 50 degrees latitude
    lon_range = (120, -120) # from 120 to -120 degrees longitude (farside)
    #user_grid = generate_grid(lat_range, lon_range, lat_steps=6, lon_steps=6)

    # define user grid as list of points of interest depending on what want to optimize for
    user_grid = [
    #    calculate_user_position_cr3bp(0, 180), # far side of moon center
        calculate_user_position_cr3bp(-23.814, 182.258) # LuSee Night location https://ideas.esa.int/core/servlet/hype/IMT?documentTableId=45087196665887682&userAction=Browse&templateName=&documentId=61bb6e6561aee3abdb505e07ee853a80 
    #   calculate_user_position_cr3bp(9.29553, 169.07779), # Best found LCRT crater # 80,000 ptential surveyed https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=9438165 
    #   calculate_user_position_cr3bp(-45.4446, 177.5991), # Chang'e 4 landing site (Von Kármán Crater) https://en.wikipedia.org/wiki/Chang%27e_4 
    # 

    #    calculate_user_position_cr3bp(-20.38, 128.97), # Tsiolkovsky Crater dark plain on far side https://science.nasa.gov/image-detail/tsiolkovsky/
    #    calculate_user_position_cr3bp(27, 148) # sea of muscovy https://planetarynames.wr.usgs.gov/Feature/3682
    ]

    # define testing scenarios
    scenarios = [
        #{"name": "4sats_1plane", "num_sats": 4, "num_planes": 1, "p_tx_dbw": 15.0, "particles": 200,  "iters": 100},
        #{"name": "6sats_1plane", "num_sats": 6, "num_planes": 1, "p_tx_dbw": 15.0, "particles": 200,  "iters": 100},
        #{"name": "4sats_2plane", "num_sats": 4, "num_planes": 2, "p_tx_dbw": 15.0, "particles": 200,  "iters": 100},
        {"name": "6sats_2plane", "num_sats": 6, "num_planes": 2, "p_tx_dbw": 15.0, "particles": 200,  "iters": 100},
        {"name": "6sats_3plane", "num_sats": 6, "num_planes": 3, "p_tx_dbw": 15.0, "particles": 200,  "iters": 100},
        #{"name": "7sats_7plane", "num_sats": 7, "num_planes": 7, "p_tx_dbw": 15.0, "particles": 200,  "iters": 100},
        #{"name": "8sats_2plane", "num_sats": 8, "num_planes": 2, "p_tx_dbw": 15.0, "particles": 200,  "iters": 100},
        #{"name": "8sats_4plane", "num_sats": 8, "num_planes": 4, "p_tx_dbw": 15.0, "particles": 200,  "iters": 100},
        {"name": "9sats_3plane", "num_sats": 9, "num_planes": 3, "p_tx_dbw": 15.0, "particles": 200,  "iters": 100},
        #{"name": "10sats_2plane", "num_sats": 10, "num_planes": 2, "p_tx_dbw": 15.0, "particles": 200,  "iters": 100},
        #{"name": "10sats_5plane", "num_sats": 10, "num_planes": 5, "p_tx_dbw": 15.0, "particles": 200,  "iters": 100},
        #{"name": "12sats_2plane", "num_sats": 12, "num_planes": 2, "p_tx_dbw": 15.0, "particles": 200,  "iters": 100},
        #{"name": "12sats_3plane", "num_sats": 12, "num_planes": 3, "p_tx_dbw": 15.0, "particles": 100,  "iters": 50},
        #{"name": "12sats_4plane", "num_sats": 12, "num_planes": 4, "p_tx_dbw": 15.0, "particles": 100,  "iters": 50},
        #{"name": "12sats_6plane", "num_sats": 12, "num_planes": 6, "p_tx_dbw": 15.0, "particles": 200,  "iters": 100},
        #"name": "15sats_3plane", "num_sats": 15, "num_planes": 3, "p_tx_dbw": 15.0, "particles": 100,  "iters": 50},
        #{"name": "16sats_4plane", "num_sats": 16, "num_planes": 4, "p_tx_dbw": 15.0, "particles": 200,  "iters": 100}
        #{"name": "18sats_3plane", "num_sats": 18, "num_planes": 3, "p_tx_dbw": 15.0, "particles": 100,  "iters": 50},
        #{"name": "18sats_6plane", "num_sats": 18, "num_planes": 6, "p_tx_dbw": 15.0, "particles": 100,  "iters": 50}
    ]

    #min_az = halo_orbits['Signed_Z_km'].min()
    #max_az = halo_orbits['Signed_Z_km'].max()

    # optimize on index bc of gap in orbits
    max_idx = len(halo_orbits) - 1

    for config in scenarios:
        scenario_name = config["name"]
        RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
        output_file = os.path.join(RESULTS_DIR, f"{scenario_name}.json")

        print(f"\n--- Running scenario: {scenario_name} ---")
        start_time = time.time()

        # create evaluator instance for this scenario
        evaluator = ObjectiveEvaluator(
            num_sats=config["num_sats"],
            num_planes=config["num_planes"],
            p_tx_dbw=config["p_tx_dbw"],
            el_mask_deg=10.0,
            cn0_filter_dbhz=30.0,
            user_positions=user_grid,
        )

        # create bounds and PSO instance
        num_planes = config["num_planes"]
        bounds = [(0, max_idx)] * num_planes + [(0.0, 1.0)] * num_planes
        print(bounds)
        pso = ParticleSwarmOptimizer(
            n_particles=config["particles"],
            n_dims=num_planes * 2,
            bounds=bounds,
            seed=1
        )

        # run optimization
        best_pos, best_score, history = pso.optimize(evaluator, 
            n_iterations=config["iters"], 
            print_progress=True
        )

        elapsed = time.time() - start_time

        # save data to file
        result_data = {
            "scenario_cfg": config,
            "best_worst_case_pdop": best_score,
            "best_parameters": best_pos.tolist(),
            "convergence_history": history,
            "compute_time_seconds": elapsed
        }

        with open(output_file, "w") as f:
            json.dump(result_data, f, indent=4)
            
        print(f"Results saved to {output_file}")

if __name__ == "__main__":
    main()
        

