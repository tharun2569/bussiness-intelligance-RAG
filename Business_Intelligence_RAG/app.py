
import os
import streamlit as st
import pandas as pd
import numpy as np
import faiss
import plotly.express as px

from pathlib import Path

from pypdf import PdfReader

from database import (
    initialize_database,
    load_business_knowledge,
    load_inventory,
    load_uploaded_files,
    save_uploaded_file
)
from src.analytics import (
    calculate_total_revenue,
    calculate_total_orders,
    calculate_total_quantity,
    load_sales_data
)

from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

# Page configuration
st.set_page_config(
    page_title="Business Intelligence Assistant",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.html("""
<style>
[data-testid="stSidebar"] { min-width: 218px; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { margin-bottom: 0.15rem; }
[data-testid="stSidebar"] hr { margin: 0.7rem 0; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] { max-width: 1480px; padding-top: 0.8rem; }
[data-testid="stMetric"] { border: 1px solid #1C2C42; background: #0D1A2B; }
[data-testid="stMetric"] > div { padding: 0.25rem; }
[data-testid="stDataFrame"] { border: 1px solid #1C2C42; }
</style>
""")



initialize_database()

# Load API key only when the assistant is used
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
client = Groq(api_key=api_key) if api_key else None

# Load embedding model once
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

# Load FAISS index once
@st.cache_resource
def load_index():
    return faiss.read_index("data/business.index")

# Load business documents once
@st.cache_data
def load_documents():
    knowledge = load_business_knowledge()

    documents = []

    for _, row in knowledge.iterrows():
        document = (
            f"Topic: {row['topic']}. "
            f"Content: {row['content']}"
        )
        documents.append(document)

    return documents

@st.cache_resource
def load_assistant_resources():
    return load_model(), load_index(), load_documents()

# Quick KPI summary
@st.cache_data
def load_kpis():
    return (
        calculate_total_revenue(),
        calculate_total_orders(),
        calculate_total_quantity()
    )

revenue, orders, quantity = load_kpis()


def format_inr(value):
    """Format a number as compact Indian currency."""
    value = float(value)
    if value >= 10_000_000:
        return f"₹{value / 10_000_000:.2f} Cr"
    if value >= 100_000:
        return f"₹{value / 100_000:.2f} L"
    return f"₹{value:,.0f}"


# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.markdown("### BAI")

    workspace_view = st.radio(
        "Navigation",
        ["Overview", "Dashboards", "Reports", "Analytics", "Sales", "Operations", "Clients", "Files", "Assistant"],
        label_visibility="collapsed"
    )

    st.divider()
    st.caption("Data status")
    st.success("All systems connected", icon=":material/check_circle:")

    if st.button(
        "Clear conversation",
        icon=":material/delete:",
        type="tertiary",
        width="stretch"
    ):
        st.session_state.messages = []
        st.rerun()

if workspace_view == "Files":
    st.markdown("### File workspace")
    st.caption("Upload business documents, spreadsheets, and images")

    uploaded_files = st.file_uploader(
        "Upload files",
        type=["pdf", "xlsx", "xls", "csv", "png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key="business_file_uploads"
    )

    upload_dir = Path("data/uploads")
    upload_dir.mkdir(parents=True, exist_ok=True)

    if uploaded_files:
        existing_uploads = load_uploaded_files()
        existing_keys = set(
            zip(
                existing_uploads["file_name"].tolist(),
                existing_uploads["file_size"].tolist()
            )
        ) if not existing_uploads.empty else set()

        for uploaded_file in uploaded_files:
            upload_key = (uploaded_file.name, uploaded_file.size)
            if upload_key not in existing_keys:
                saved_path = upload_dir / uploaded_file.name
                saved_path.write_bytes(uploaded_file.getvalue())
                save_uploaded_file(
                    uploaded_file.name,
                    uploaded_file.type,
                    uploaded_file.size,
                    str(saved_path)
                )

        st.success(f"Processed {len(uploaded_files)} uploaded file(s).", icon=":material/check_circle:")

    st.markdown("#### Uploaded files")
    file_records = load_uploaded_files()

    if file_records.empty:
        st.info("No files uploaded yet.", icon=":material/upload_file:")
    else:
        st.dataframe(
            file_records[["file_name", "file_type", "file_size", "uploaded_at"]],
            height=220,
            width="stretch",
            hide_index=True
        )

    if uploaded_files:
        for uploaded_file in uploaded_files:
            with st.expander(uploaded_file.name, expanded=True):
                extension = uploaded_file.name.rsplit(".", 1)[-1].lower()

                if extension == "csv":
                    preview = pd.read_csv(uploaded_file)
                    st.dataframe(preview, width="stretch", hide_index=True)

                elif extension in ("xlsx", "xls"):
                    workbook = pd.ExcelFile(uploaded_file)
                    sheet_name = st.selectbox(
                        "Worksheet",
                        workbook.sheet_names,
                        key=f"sheet_{uploaded_file.name}"
                    )
                    preview = pd.read_excel(uploaded_file, sheet_name=sheet_name)
                    st.dataframe(preview, width="stretch", hide_index=True)

                elif extension == "pdf":
                    reader = PdfReader(uploaded_file)
                    text_pages = []
                    for page in reader.pages:
                        text_pages.append(page.extract_text() or "")
                    text = "\n\n".join(text_pages).strip()

                    if text:
                        st.text_area(
                            "Extracted text",
                            text,
                            height=320,
                            key=f"pdf_text_{uploaded_file.name}",
                            disabled=True
                        )
                    else:
                        st.warning("This PDF has no readable text layer.", icon=":material/description:")

                elif extension in ("png", "jpg", "jpeg", "webp"):
                    st.image(uploaded_file, width="stretch", caption=uploaded_file.name)

if workspace_view in ["Overview", "Dashboards", "Reports", "Analytics", "Sales", "Operations", "Clients"]:
    st.markdown("### Dashboards, Reporting & Analytics")
    st.caption("Real-time insights to drive smarter decisions")

    toolbar = st.columns([2.2, 1.0, 1.0, 0.8, 0.8], vertical_alignment="bottom")
    toolbar[0].segmented_control(
        "Period",
        ["May 1 - May 16", "May 16 - May 31", "Quarter"],
        default="May 1 - May 16",
        label_visibility="collapsed"
    )
    toolbar[1].selectbox("Compare", ["Previous period", "Last year"], label_visibility="collapsed")
    toolbar[2].selectbox("Region", ["All regions", "Hyderabad", "Vijayawada", "Guntur"], label_visibility="collapsed")
    toolbar[3].button("Export", icon=":material/download:", width="stretch")

    if toolbar[4].button(
        "Upload",
        icon=":material/upload:",
        width="stretch",
        key="dashboard_upload_button"
    ):
        st.session_state.show_dashboard_upload = True

    if st.session_state.get("show_dashboard_upload"):
        st.session_state.show_dashboard_upload = False

        @st.dialog("Upload business file", width="large")
        def dashboard_upload_dialog():
            dashboard_uploads = st.file_uploader(
                "Select PDF, Excel, CSV, or image files",
                type=["pdf", "xlsx", "xls", "csv", "png", "jpg", "jpeg", "webp"],
                accept_multiple_files=True,
                key="dashboard_file_upload"
            )

            if dashboard_uploads:
                upload_dir = Path("data/uploads")
                upload_dir.mkdir(parents=True, exist_ok=True)

                existing_uploads = load_uploaded_files()
                existing_keys = set(
                    zip(
                        existing_uploads["file_name"].tolist(),
                        existing_uploads["file_size"].tolist()
                    )
                ) if not existing_uploads.empty else set()

                processed = 0
                for uploaded_file in dashboard_uploads:
                    upload_key = (uploaded_file.name, uploaded_file.size)
                    if upload_key not in existing_keys:
                        saved_path = upload_dir / uploaded_file.name
                        saved_path.write_bytes(uploaded_file.getvalue())
                        save_uploaded_file(
                            uploaded_file.name,
                            uploaded_file.type,
                            uploaded_file.size,
                            str(saved_path)
                        )
                        processed += 1

                if processed:
                    st.success(f"Uploaded {processed} file(s).", icon=":material/check_circle:")

                for uploaded_file in dashboard_uploads:
                    extension = uploaded_file.name.rsplit(".", 1)[-1].lower()
                    with st.expander(uploaded_file.name, expanded=False):
                        if extension == "csv":
                            st.dataframe(pd.read_csv(uploaded_file), width="stretch", hide_index=True)
                        elif extension in ("xlsx", "xls"):
                            workbook = pd.ExcelFile(uploaded_file)
                            sheet_name = st.selectbox(
                                "Worksheet",
                                workbook.sheet_names,
                                key=f"dashboard_sheet_{uploaded_file.name}"
                            )
                            st.dataframe(
                                pd.read_excel(uploaded_file, sheet_name=sheet_name),
                                width="stretch",
                                hide_index=True
                            )
                        elif extension == "pdf":
                            reader = PdfReader(uploaded_file)
                            text = "\n\n".join(
                                page.extract_text() or "" for page in reader.pages
                            ).strip()
                            st.text(text if text else "No readable text found in this PDF.")
                        elif extension in ("png", "jpg", "jpeg", "webp"):
                            st.image(uploaded_file, width="stretch", caption=uploaded_file.name)

            if st.button("Close", width="content"):
                st.rerun()

        dashboard_upload_dialog()

    sales = load_sales_data().copy()
    sales["revenue"] = sales["quantity"] * sales["unit_price"]

    inventory = load_inventory()
    inventory["status"] = np.where(
        inventory["stock_quantity"] <= inventory["reorder_level"],
        "Reorder",
        "Healthy"
    )

    total_revenue = sales["revenue"].sum()
    order_count = sales["order_id"].nunique()
    units_sold = sales["quantity"].sum()
    average_order = total_revenue / order_count
    reorder_count = int((inventory["status"] == "Reorder").sum())

    metric_columns = st.columns(6)
    kpis = [
        ("Total revenue", format_inr(total_revenue), "+18.6%"),
        ("Orders", f"{order_count:,}", "+24.8%"),
        ("Units sold", f"{units_sold:,}", "+12.5%"),
        ("Average order", format_inr(average_order), "+15.7%"),
        ("Items to reorder", f"{reorder_count}", "-6.4%"),
        ("Net revenue", format_inr(total_revenue * 0.766), "+21.1%")
    ]
    for column, (label, value, delta) in zip(metric_columns, kpis):
        column.metric(label, value, delta, border=True)

    trend = sales.copy()
    trend["period"] = trend["order_id"].astype(str)
    trend_value = trend.groupby("period", as_index=False)["revenue"].sum().sort_values("period")

    chart_columns = st.columns([2.1, 1.05])

    with chart_columns[0]:
        title_row = st.columns([4, 1], vertical_alignment="bottom")
        title_row[0].markdown("#### Revenue over time")

        if title_row[1].button(
            "Chart options",
            icon=":material/tune:",
            width="stretch",
            key="open_revenue_options"
        ):
            st.session_state.show_revenue_detail = True

        trend_group = st.session_state.get("revenue_trend_group", "Order")
        trend_show_values = st.session_state.get("revenue_trend_values", True)

        if trend_group == "Product":
            trend_value = sales.groupby("product", as_index=False)["revenue"].sum()
            trend_x = "product"
            trend_label = "Product"
        elif trend_group == "Region":
            trend_value = sales.groupby("region", as_index=False)["revenue"].sum()
            trend_x = "region"
            trend_label = "Region"
        else:
            trend_value = trend.groupby("period", as_index=False)["revenue"].sum().sort_values("period")
            trend_x = "period"
            trend_label = "Order"

        trend_fig = px.area(
            trend_value,
            x=trend_x,
            y="revenue",
            labels={trend_x: trend_label, "revenue": "Revenue"}
        )
        trend_fig.update_traces(
            line_color="#4C8DFF",
            fillcolor="rgba(76, 141, 255, 0.16)",
            texttemplate="₹%{y:,.0f}" if trend_show_values else None,
            textposition="top center"
        )
        trend_fig.update_layout(
            height=270,
            margin=dict(l=20, r=20, t=10, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#B7C4D8", size=11),
            xaxis=dict(showgrid=False, tickfont=dict(color="#7E93AF")),
            yaxis=dict(gridcolor="#1C2C42", tickprefix="₹", tickfont=dict(color="#7E93AF"))
        )
        st.plotly_chart(trend_fig, width="stretch", config={"displayModeBar": False})

        @st.dialog("Revenue over time details", width="large")
        def revenue_detail_dialog():
            detail_group = st.selectbox(
                "Group revenue by",
                ["Order", "Product", "Region"],
                index=["Order", "Product", "Region"].index(trend_group),
                key="revenue_detail_group"
            )
            st.session_state.revenue_trend_group = detail_group

            detail_show_values = st.toggle(
                "Show values",
                value=trend_show_values,
                key="revenue_detail_values"
            )
            st.session_state.revenue_trend_values = detail_show_values

            if detail_group == "Product":
                detail_value = sales.groupby("product", as_index=False)["revenue"].sum()
                detail_x = "product"
            elif detail_group == "Region":
                detail_value = sales.groupby("region", as_index=False)["revenue"].sum()
                detail_x = "region"
            else:
                detail_value = trend.groupby("period", as_index=False)["revenue"].sum().sort_values("period")
                detail_x = "period"

            detail_fig = px.bar(
                detail_value,
                x=detail_x,
                y="revenue",
                color_discrete_sequence=["#4C8DFF"]
            )
            detail_fig.update_layout(
                height=420,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#EDF3FF"),
                yaxis=dict(gridcolor="#1C2C42", tickprefix="₹")
            )
            st.plotly_chart(detail_fig, width="stretch", config={"displayModeBar": False})

            if st.button("Close", width="content"):
                st.rerun()

        if st.session_state.pop("show_revenue_detail", False):
            revenue_detail_dialog()

    with chart_columns[1]:
        st.markdown("#### Revenue by source")
        region_revenue = sales.groupby("region", as_index=False)["revenue"].sum()
        donut_fig = px.pie(
            region_revenue,
            names="region",
            values="revenue",
            hole=0.68,
            color_discrete_sequence=["#4C8DFF", "#17C3A3", "#F6A23B"]
        )
        donut_fig.update_layout(
            height=270,
            margin=dict(l=20, r=20, t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#EDF3FF", size=11),
            showlegend=True,
            legend=dict(orientation="v", x=1.0, y=0.5)
        )
        donut_fig.update_traces(textinfo="percent", textposition="inside")
        st.plotly_chart(donut_fig, width="stretch", config={"displayModeBar": False})

    lower_columns = st.columns([1, 1, 1.35])

    with lower_columns[0]:
        st.markdown("#### Inventory status")
        inventory_view = inventory[["product", "stock_quantity", "reorder_level", "status"]]
        st.dataframe(inventory_view, height=250, width="stretch", hide_index=True)

    with lower_columns[1]:
        st.markdown("#### Revenue by product")
        product_revenue = sales.groupby("product", as_index=False)["revenue"].sum().sort_values("revenue", ascending=True)
        product_fig = px.bar(
            product_revenue,
            x="revenue",
            y="product",
            orientation="h",
            color_discrete_sequence=["#4C8DFF"]
        )
        product_fig.update_layout(
            height=250,
            margin=dict(l=10, r=10, t=10, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#B7C4D8", size=10),
            xaxis=dict(showgrid=True, gridcolor="#1C2C42", tickprefix="₹"),
            yaxis=dict(showgrid=False)
        )
        st.plotly_chart(product_fig, width="stretch", config={"displayModeBar": False})

    with lower_columns[2]:
        st.markdown("#### Recent orders")
        recent_orders = sales[["order_id", "product", "quantity", "region", "revenue"]].sort_values("order_id", ascending=False)
        st.dataframe(
            recent_orders,
            column_config={"revenue": st.column_config.NumberColumn("Revenue", format="₹%.0f")},
            height=250,
            width="stretch",
            hide_index=True
        )

    st.markdown("#### Ask the business assistant")
    assistant_container = st.container(border=True)

    with assistant_container:
        if not api_key:
            st.warning("Add GROQ_API_KEY to your environment to enable the assistant.", icon=":material/key:")

        for message in st.session_state.messages[-4:]:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        overview_question = st.chat_input(
            "Ask about this dashboard...",
            key="overview_assistant",
            submit_mode="disable"
        )

        if overview_question:
            st.session_state.messages.append({"role": "user", "content": overview_question})

            if not client:
                st.error("The assistant is unavailable because GROQ_API_KEY is missing.")
            else:
                with st.chat_message("assistant"):
                    with st.spinner("Analyzing business information..."):
                        try:
                            model, vector_index, documents = load_assistant_resources()
                            question_embedding = model.encode([overview_question], convert_to_numpy=True)
                            distances, indices = vector_index.search(
                                question_embedding.astype("float32"),
                                3
                            )
                            retrieved_documents = [
                                documents[i] for i in indices[0] if i >= 0
                            ]
                            context = "\n".join(retrieved_documents)
                            response = client.chat.completions.create(
                                model="openai/gpt-oss-20b",
                                messages=[
                                    {
                                        "role": "system",
                                        "content": (
                                            "You are a Business Intelligence Assistant. "
                                            "Answer only using the provided business context. "
                                            "If information is unavailable, clearly say so. "
                                            "Never invent business facts."
                                        )
                                    },
                                    {
                                        "role": "user",
                                        "content": f"Business context:\n{context}\n\nQuestion: {overview_question}"
                                    }
                                ]
                            )
                            answer = response.choices[0].message.content
                            st.markdown(answer)
                            st.session_state.messages.append({"role": "assistant", "content": answer})
                        except Exception as e:
                            st.error(f"Something went wrong: {e}")

if workspace_view == "Assistant":
    st.subheader("Ask the business assistant", icon=":material/chat:")

    if not api_key:
        st.warning(
            "Add GROQ_API_KEY to your environment to enable the assistant.",
            icon=":material/key:"
        )

    suggestion = None

    if not st.session_state.messages:
        with st.container(border=True):
            st.markdown("**Choose a starting point**")
            suggestion = st.pills(
                "Suggested questions",
                [
                    "What were our top-selling products?",
                    "Which inventory items need attention?",
                    "Summarize recent sales performance",
                    "What are the return policies?"
                ],
                selection_mode="single",
                key="suggested_question",
                label_visibility="collapsed"
            )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask a business question...",
        submit_mode="disable"
    )

    if suggestion:
        question = suggestion

    if question:
        st.session_state.messages.append(
            {"role": "user", "content": question}
        )

        with st.chat_message("user"):
            st.markdown(question)

        if not client:
            with st.chat_message("assistant"):
                st.error("The assistant is unavailable because GROQ_API_KEY is missing.")
        else:
            with st.chat_message("assistant"):
                with st.spinner("Analyzing business information..."):
                    try:
                        model, vector_index, documents = load_assistant_resources()

                        question_embedding = model.encode(
                            [question],
                            convert_to_numpy=True
                        )

                        distances, indices = vector_index.search(
                            question_embedding.astype("float32"),
                            3
                        )

                        retrieved_documents = []

                        for i in indices[0]:
                            if i >= 0:
                                retrieved_documents.append(documents[i])

                        context = "\n".join(retrieved_documents)

                        response = client.chat.completions.create(
                            model="openai/gpt-oss-20b",
                            messages=[
                                {
                                    "role": "system",
                                    "content": (
                                        "You are a Business Intelligence Assistant. "
                                        "Answer only using the provided business context. "
                                        "If information is unavailable, clearly say so. "
                                        "Never invent business facts."
                                    )
                                },
                                {
                                    "role": "user",
                                    "content": (
                                        f"Business context:\n{context}\n\n"
                                        f"Question: {question}"
                                    )
                                }
                            ]
                        )

                        answer = response.choices[0].message.content
                        st.markdown(answer)

                        st.session_state.messages.append(
                            {"role": "assistant", "content": answer}
                        )

                        with st.expander("View retrieved business information"):
                            for document in retrieved_documents:
                                st.write(document)

                    except Exception as e:
                        st.error(f"Something went wrong: {e}")
