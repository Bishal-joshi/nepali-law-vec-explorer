import gradio as gr
from LawVec import model  # your LawVec instance with updated methods

# ---------------------- Wrapper functions ----------------------


def similar_words_ui(word, topn=10):
    try:
        results = model.most_similar(word, topn=topn)
        html = "<div style='max-height:300px; overflow-y:auto;'><table style='width:100%; border-collapse: collapse;'>"
        html += "<tr><th style='text-align:left'>Word</th><th style='text-align:left'>Similarity</th></tr>"
        for w, s in results:
            html += f"<tr><td>{w}</td><td>{s:.4f}</td></tr>"
        html += "</table></div>"
        return html
    except KeyError:
        return f"<p>Word '{word}' not in vocabulary!</p>"


def analogy_ui(word_a, word_b, word_c, topn=10):
    if not word_a or not word_b or not word_c:
        return "<p>Please enter all three words for analogy.</p>"
    try:
        results = model.analogy(word_a, word_b, word_c, topn=topn)
        html = f"<p><b>{word_a} - {word_b} + {word_c} ≈ ?</b></p>"
        html += "<div style='max-height:300px; overflow-y:auto;'><table style='width:100%; border-collapse: collapse;'>"
        html += "<tr><th style='text-align:left'>Word</th><th style='text-align:left'>Similarity</th></tr>"
        for w, s in results:
            html += f"<tr><td>{w}</td><td>{s:.4f}</td></tr>"
        html += "</table></div>"
        return html
    except KeyError as e:
        return f"<p>Word not in vocabulary! {e}</p>"

# ---------------------- Gradio Interface ----------------------


def run_lawvec(mode, word1, word2="", word3="", topn=10):
    if mode == "Similar Words":
        return similar_words_ui(word1, topn=topn)
    elif mode == "Analogy":
        return analogy_ui(word1, word2, word3, topn=topn)
    else:
        return "<p>Invalid mode selected.</p>"


with gr.Blocks() as iface:
    gr.Markdown(
        "<h1>LawVec Explorer</h1><p>Find similar words or do word analogy.</p>")

    with gr.Row():
        mode_dropdown = gr.Dropdown(["Similar Words", "Analogy"], label="Mode")

    with gr.Row():
        word1 = gr.Textbox(label="Word 1")
        word2 = gr.Textbox(label="Word 2 (only for Analogy)")
        word3 = gr.Textbox(label="Word 3 (only for Analogy)")

    topn_slider = gr.Slider(1, 20, value=10, step=1, label="Top N results")

    output = gr.HTML(label="Output", elem_id="output-box")

    def update_fields(mode_value):
        if mode_value == "Similar Words":
            return gr.update(visible=True), gr.update(visible=False, value=""), gr.update(visible=False, value="")
        else:
            return gr.update(visible=True), gr.update(visible=True), gr.update(visible=True)

    mode_dropdown.change(
        fn=update_fields,
        inputs=mode_dropdown,
        outputs=[word1, word2, word3]
    )

    run_button = gr.Button("Run")
    run_button.click(
        fn=run_lawvec,
        inputs=[mode_dropdown, word1, word2, word3, topn_slider],
        outputs=output
    )

iface.launch()
