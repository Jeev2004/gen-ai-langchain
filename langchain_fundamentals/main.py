import streamlit as st
from langchain_helper import generate_restaurant_name

st.title("Restaurant Name Generator")

cuisine_type = st.sidebar.selectbox("Select Cuisine Type", ["Italian", "Chinese", "Mexican", "Indian", "French"])



if cuisine_type:
    response = generate_restaurant_name(cuisine_type)
    st.header(response['restaurant_name'].strip())
    menu_items = response['menu_items'].strip().split(', ')
    st.subheader("Menu Items")
    for item in menu_items:
        st.write(f"- {item}")