from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# ── Load Model Pack ──────────────────────────────────────────────────
data_pack   = joblib.load('model/fertilizer_model_pack.pkl')
model       = data_pack["classifier"]
le_state    = data_pack["le_state"]
le_city     = data_pack["le_city"]
le_crop     = data_pack["le_crop"]
le_fert     = data_pack["le_fert"]
states_data = data_pack["states_dict"]

# ── Load & Pre-compute Dataset Analytics ────────────────────────────
df = pd.read_csv('Industry_Realistic_Crops_yield.csv')


def compute_insights(filtered_df):
    """Compute insight chart data from any (filtered or full) dataframe."""
    if filtered_df.empty:
        return None

    # 1. NPK requirements per crop
    npk = filtered_df.groupby('Crop')[['N_req_kg_per_ha','P_req_kg_per_ha','K_req_kg_per_ha']].mean().round(2)
    crops_list = npk.index.tolist()

    # 2. Average yield per crop
    yield_crop = filtered_df.groupby('Crop')['Yield_kg_per_ha'].mean().round(1).to_dict()

    # 3. Fertilizer performance (avg yield)
    fert_yield = filtered_df.groupby('Fertilizer_Name')['Yield_kg_per_ha'].mean().round(1)
    fert_yield = fert_yield.sort_values(ascending=False)

    # 4. Fertilizer usage distribution
    fert_dist = filtered_df['Fertilizer_Name'].value_counts()

    # 5. Yield trend over decades (every 5 years + 2017)
    trend_years = sorted(set(
        [y for y in sorted(filtered_df['Year'].unique()) if y % 5 == 0] + [int(filtered_df['Year'].max())]
    ))
    trend_df = filtered_df[filtered_df['Year'].isin(trend_years)]\
        .groupby(['Year','Crop'])['Yield_kg_per_ha'].mean().round(1).reset_index()
    pivot = trend_df.pivot(index='Year', columns='Crop', values='Yield_kg_per_ha').fillna(0).reset_index()

    # 6. Top 10 states by average yield
    state_yield = filtered_df.groupby('State Name')['Yield_kg_per_ha'].mean()\
        .sort_values(ascending=False).head(10).round(1)

    # 7. Crop-Fertilizer pairing (stacked bar)
    crop_fert = filtered_df.groupby(['Crop','Fertilizer_Name']).size().reset_index(name='count')
    fert_names = sorted(filtered_df['Fertilizer_Name'].unique().tolist())

    # 8. State-level NPK (top 10 by N requirement)
    state_npk = filtered_df.groupby('State Name')[['N_req_kg_per_ha','P_req_kg_per_ha','K_req_kg_per_ha']].mean().round(2)
    state_npk = state_npk.sort_values('N_req_kg_per_ha', ascending=False).head(10)

    # Summary stats for location panel
    summary = {
        'records':    int(len(filtered_df)),
        'avg_yield':  float(round(filtered_df['Yield_kg_per_ha'].mean(), 1)),
        'avg_n':      float(round(filtered_df['N_req_kg_per_ha'].mean(), 2)),
        'avg_p':      float(round(filtered_df['P_req_kg_per_ha'].mean(), 2)),
        'avg_k':      float(round(filtered_df['K_req_kg_per_ha'].mean(), 2)),
        'avg_rain':   float(round(filtered_df['Rainfall_mm'].mean(), 1)),
        'avg_ph':     float(round(filtered_df['pH'].mean(), 2)),
        'top_crop':   str(filtered_df.groupby('Crop')['Yield_kg_per_ha'].mean().idxmax()),
        'top_fert':   str(filtered_df['Fertilizer_Name'].value_counts().idxmax()),
        'year_start': int(filtered_df['Year'].min()),
        'year_end':   int(filtered_df['Year'].max()),
    }

    return {
        "crops":    crops_list,
        "n_vals":   npk['N_req_kg_per_ha'].tolist(),
        "p_vals":   npk['P_req_kg_per_ha'].tolist(),
        "k_vals":   npk['K_req_kg_per_ha'].tolist(),
        "yield_crop": yield_crop,
        "fert_names":  fert_yield.index.tolist(),
        "fert_yield":  fert_yield.tolist(),
        "fert_dist_labels": fert_dist.index.tolist(),
        "fert_dist_vals":   fert_dist.tolist(),
        "trend_years":  pivot['Year'].tolist(),
        "trend_crops":  [c for c in crops_list if c in pivot.columns],
        "trend_data":   {c: pivot[c].tolist() for c in crops_list if c in pivot.columns},
        "top_states":       state_yield.index.tolist(),
        "top_states_yield": state_yield.tolist(),
        "fert_names_pairing": fert_names,
        "crop_fert_data": {
            crop: [
                int(crop_fert[(crop_fert['Crop']==crop) & (crop_fert['Fertilizer_Name']==f)]['count'].values[0])
                if len(crop_fert[(crop_fert['Crop']==crop) & (crop_fert['Fertilizer_Name']==f)]) > 0 else 0
                for f in fert_names
            ] for crop in crops_list
        },
        "state_npk_states": state_npk.index.tolist(),
        "state_n": state_npk['N_req_kg_per_ha'].tolist(),
        "state_p": state_npk['P_req_kg_per_ha'].tolist(),
        "state_k": state_npk['K_req_kg_per_ha'].tolist(),
        "summary": summary,
    }


def build_insights():
    return compute_insights(df)


def build_dashboard_stats():
    stats = {}

    stats['total_crops']       = int(df['Crop'].nunique())
    stats['total_fertilizers'] = int(df['Fertilizer_Name'].nunique())
    stats['total_states']      = int(df['State Name'].nunique())
    stats['total_cities']      = int(df['Dist Name'].nunique())
    stats['total_records']     = len(df)
    stats['year_start']        = int(df['Year'].min())
    stats['year_end']          = int(df['Year'].max())

    stats['avg_yield']    = float(round(df['Yield_kg_per_ha'].mean(), 1))
    stats['avg_nitrogen'] = float(round(df['N_req_kg_per_ha'].mean(), 2))
    stats['avg_ph']       = float(round(df['pH'].mean(), 2))
    stats['avg_rain']     = float(round(df['Rainfall_mm'].mean(), 1))
    stats['top_crop']     = str(df.groupby('Crop')['Yield_kg_per_ha'].mean().idxmax())
    stats['top_fert']     = str(df['Fertilizer_Name'].value_counts().idxmax())

    crop_dist = df['Crop'].value_counts().head(10)
    stats['crop_dist_labels'] = crop_dist.index.tolist()
    stats['crop_dist_vals']   = [int(x) for x in crop_dist.values.tolist()]

    fert_dist = df['Fertilizer_Name'].value_counts().head(8)
    stats['fert_dist_labels'] = fert_dist.index.tolist()
    stats['fert_dist_vals']   = [int(x) for x in fert_dist.values.tolist()]

    yield_crop = df.groupby('Crop')['Yield_kg_per_ha'].mean().sort_values(ascending=False).round(1)
    stats['yield_crop_labels'] = yield_crop.index.tolist()
    stats['yield_crop_vals']   = [float(x) for x in yield_crop.values.tolist()]

    year_trend = df.groupby('Year')['Yield_kg_per_ha'].mean().round(1)
    stats['year_trend_labels'] = [int(x) for x in year_trend.index.tolist()]
    stats['year_trend_vals']   = [float(x) for x in year_trend.values.tolist()]

    state_yield = df.groupby('State Name')['Yield_kg_per_ha'].mean()\
        .sort_values(ascending=False).head(8).round(1)
    stats['state_labels'] = state_yield.index.tolist()
    stats['state_yields'] = [float(x) for x in state_yield.values.tolist()]

    # ── MODEL COMPARISON (Accuracy) ──
    comparison = {
        'labels': ['Random Forest', 'XGBoost', 'SVM', 'Logistic Reg'],
        'accuracies': [62.25, 71.45, 64.0, 62.7]
    }

    return stats, comparison


# ── Routes ───────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html',
                           states=sorted(states_data.keys()),
                           crops=sorted(le_crop.classes_))


@app.route('/get_cities/<state>')
def get_cities(state):
    cities = states_data.get(state, [])
    return jsonify(sorted(cities))


# ✦ NEW — returns filtered chart data for a state (and optionally district)
@app.route('/get_location_insights/<state>/<district>')
def get_location_insights(state, district):
    try:
        filtered = df[df['State Name'] == state]
        if district != 'ALL':
            filtered = filtered[filtered['Dist Name'] == district]

        if filtered.empty:
            return jsonify({'error': 'No data found for this location'}), 404

        data = compute_insights(filtered)
        return jsonify(data)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/predict', methods=['POST'])
def predict():
    try:
        state = request.form['state']
        city  = request.form['city']
        crop  = request.form['crop']
        n     = float(request.form['n'])
        p     = float(request.form['p'])
        k     = float(request.form['k'])
        temp  = float(request.form['temp'])
        hum   = float(request.form['hum'])
        ph    = float(request.form['ph'])
        rain  = float(request.form['rain'])

        s_enc  = le_state.transform([state])[0]
        c_enc  = le_city.transform([city])[0]
        cr_enc = le_crop.transform([crop])[0]

        input_df = pd.DataFrame([[s_enc, c_enc, cr_enc, n, p, k, temp, hum, ph, rain]],
                                 columns=data_pack["feature_names"])

        pred_enc   = model.predict(input_df)
        prediction = le_fert.inverse_transform(pred_enc)[0]

        return render_template('index.html',
                               prediction=prediction,
                               states=sorted(states_data.keys()),
                               crops=sorted(le_crop.classes_))
    except Exception as e:
        return str(e), 400


@app.route('/dashboard')
def dashboard():
    stats, comparison = build_dashboard_stats()
    return render_template('dashboard.html', stats=stats, comparison=comparison)


@app.route('/insights')
def insights():
    data = build_insights()
    # ✦ FIX — pass states list so the dropdown populates
    return render_template('insights.html',
                           data=data,
                           states=sorted(states_data.keys()))


if __name__ == '__main__':
    app.run(debug=True)