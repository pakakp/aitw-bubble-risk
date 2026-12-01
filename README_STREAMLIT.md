# Revised bubble-risk Streamlit model

Run with `pip install -r requirements.txt` and `streamlit run app.py`.

Revision 2 separates measured formulation/wood inputs, initial and boundary conditions, calibration parameters, and numerical controls. It adds cure pressure, initial acetone fraction, cure surface boundary, initial/surface gas pressures, diffusivity temperature and conversion dependence, relative gas transport, commercial initiator active fraction, and case JSON import/export.

“Bubble-free” is reported as “no bubbling predicted”: the criterion remains R <= 1 in this screening model. Permeability is only used to infer effective diffusivity; pressure-driven Darcy flow is not included.

### Parameter evidence integration

The Inputs tab now shows a long explanation, recommended screening range, evidence status and source note in each numeric field's help tooltip. Values outside a recommended range remain usable but are visibly flagged, because the ranges are guidance rather than universal physical bounds.

The Parameter sources tab provides the complete, downloadable table. `parameter_info.py` is the single UI metadata source for descriptions, defaults, ranges, status labels and traceability notes. The physics solver still reads numerical values from the selected presets and user inputs.

The HEMA reference preset was updated to 1.073 g/mL, D_free = 6e-10 m2/s, Delta H_p = 49.8 kJ/mol, c_p = 1.7 J/g/K and K_pt,70 = 0.27. These values remain subject to the status and caveats shown in the app. The default BPO loading is 0.3 wt%, alpha_trap is 0.2, and the default cure boundary is sealed.
