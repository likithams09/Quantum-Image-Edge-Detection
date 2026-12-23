import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Quantum Image Edge Detection",
    layout="wide"
)

st.title("Quantum Image Edge Detection")
st.success("Dashboard is running successfully!")

st.header("Project Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Algorithm", "Quantum Edge Detection")
col2.metric("Level", "Intermediate")
col3.metric("Framework", "Qiskit")

st.subheader("Test Image")

image = np.zeros((100, 100))
image[25:75, 25:75] = 255

st.image(image, caption="Sample Test Image", clamp=True)

st.subheader("Test Graph")

fig, ax = plt.subplots()
ax.plot([1, 2, 3, 4, 5], [2, 4, 3, 5, 7])
ax.set_title("Sample Edge Detection Results")
st.pyplot(fig)

st.success("All dashboard components loaded!")
