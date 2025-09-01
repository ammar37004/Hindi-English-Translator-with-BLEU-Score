import tkinter as tk
from tkinter import ttk
from dataset import translate, detect_language, calculate_bleu_score
import nltk
nltk.download('punkt')

class TranslationApp:
    def __init__(self, master):
        self.master = master
        master.title("Hindi-English Translator")
        master.geometry("400x400")

        # Input text
        ttk.Label(master, text="Enter text:").grid(row=0, column=0, padx=5, pady=5)
        self.input_text = tk.Text(master, height=5, width=40)
        self.input_text.grid(row=1, column=0, columnspan=3, padx=5, pady=5)

        # Translate button
        ttk.Button(master, text="Translate", command=self.translate_text).grid(row=2, column=0, columnspan=3, padx=5, pady=5)

        # Output text
        ttk.Label(master, text="Translation:").grid(row=3, column=0, padx=5, pady=5)
        self.output_text = tk.Text(master, height=5, width=40, state="disabled")
        self.output_text.grid(row=4, column=0, columnspan=3, padx=5, pady=5)

        # Translation quality display
        self.quality_label = ttk.Label(master, text="")
        self.quality_label.grid(row=5, column=0, columnspan=3, padx=5, pady=5)

        # Reference text input
        ttk.Label(master, text="Reference translation (for BLEU):").grid(row=6, column=0, padx=5, pady=5)
        self.reference_text = tk.Text(master, height=2, width=40)
        self.reference_text.grid(row=7, column=0, columnspan=3, padx=5, pady=5)

    def translate_text(self):
        input_text = self.input_text.get("1.0", "end-1c")
        source_lang = detect_language(input_text)
        translation = translate(input_text, source_lang)

        self.output_text.config(state="normal")
        self.output_text.delete("1.0", "end")
        self.output_text.insert("1.0", translation)
        self.output_text.config(state="disabled")

        # Calculate and display translation quality using BLEU score
        reference = self.reference_text.get("1.0", "end-1c")
        if reference:
            bleu_score = calculate_bleu_score(reference, translation)
            self.quality_label.config(text=f"Translation Quality (BLEU): {bleu_score:.4f}")
        else:
            self.quality_label.config(text="Enter reference translation for BLEU score")

if __name__ == "__main__":
    root = tk.Tk()
    app = TranslationApp(root)
    root.mainloop()