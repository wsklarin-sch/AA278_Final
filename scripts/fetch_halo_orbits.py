import requests
import pandas as pd

def fetch_full_halo_family():
    url = "https://ssd-api.jpl.nasa.gov/periodic_orbits.api"
    LU = 389703.0 # JPL Length Unit in km
    
    print("Fetching Earth-Moon L2 Northern Halos...")
    res_n = requests.get(url, params={"sys": "earth-moon", "family": "halo", "libr": 2, "branch": "N"})
    df_n = pd.DataFrame(res_n.json()['data'], columns=res_n.json()['fields']).astype(float)
    df_n['branch'] = 'N'
    
    print("Fetching Earth-Moon L2 Southern Halos...")
    res_s = requests.get(url, params={"sys": "earth-moon", "family": "halo", "libr": 2, "branch": "S"})
    df_s = pd.DataFrame(res_s.json()['data'], columns=res_s.json()['fields']).astype(float)
    df_s['branch'] = 'S'
    
    # Combine them into one massive database
    df = pd.concat([df_n, df_s], ignore_index=True)
    
    # Create the Continuous Search Variable (Signed Z in km)
    # df['z'] is the starting z-position. It is positive for N, negative for S.
    df['Signed_Z_km'] = df['z'] * LU
    
    # Sort from most negative (Deep South) to most positive (High North)
    df = df.sort_values(by='Signed_Z_km').reset_index(drop=True)
    
    print(f"Successfully downloaded {len(df)} total orbits!")
    return df

if __name__ == "__main__":
    full_db = fetch_full_halo_family()
    full_db.to_csv("./data/l2_full_halos.csv", index=False)