# extinction_calculator.py

import pandas as pd
import numpy as np
import os

def calculate_extinction(input_path, output_dir=None, output_filename=None, return_df=True):
    """
    Calculate extinction from a CSV file with columns: Wavelength, I0, D, I

    Parameters:
    ----------
    input_path : str
        Path to the input CSV file
    output_dir : str, optional
        Directory to save the output CSV (default: same as input)
    output_filename : str, optional
        Name of the output CSV file (default: append "_with_ext.csv")
    return_df : bool
        Whether to return the processed DataFrame

    Returns:
    -------
    pd.DataFrame or None
    """
    df = pd.read_csv(input_path)

    # 确保列命名一致
    df.columns = ['Wavelength', 'I0', 'D', 'I']

    # 计算 extinction
    with np.errstate(divide='ignore', invalid='ignore'):
        extinction = -np.log10((df['I'] - df['D']) / (df['I0'] - df['D']))
        extinction = np.where(np.isfinite(extinction), extinction, np.nan)

    df['Extinction'] = extinction

    # 输出文件路径处理
    if output_dir is not None:
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        if output_filename is None:
            base = os.path.basename(input_path)
            output_filename = base.replace(".csv", "_with_ext.csv")
        output_path = os.path.join(output_dir, output_filename)
        df.to_csv(output_path, index=False)
        print(f"✅ Saved extinction data to: {output_path}")

    return df if return_df else None
