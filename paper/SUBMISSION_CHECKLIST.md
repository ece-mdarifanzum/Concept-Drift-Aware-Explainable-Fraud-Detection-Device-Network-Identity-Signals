# IEEE Conference Submission Checklist

Target format: **IEEE Double-Column Conference (`IEEEtran`, max 6 pages, <= 3 MB PDF, embedded Type 1/TrueType fonts only, no Type 3 fonts)**.

## Before Submitting
1. Update the 3 author metadata placeholders in `paper/main.tex`:
   - `University Name` (both author blocks)
   - `2nd Supervisor Name`
   - `supervisor@example.com`
2. Recompile `paper/main.pdf`:
   ```powershell
   cd paper
   pdflatex -interaction=nonstopmode main.tex
   bibtex main
   pdflatex -interaction=nonstopmode main.tex
   pdflatex -interaction=nonstopmode main.tex
   ```
3. Verify page count is `<= 6 pages` and PDF size is `<= 3 MB`.
4. Validate final camera-ready PDF with **IEEE PDF eXpress** using your target conference ID before uploading to Microsoft CMT.
5. Do not cite or fabricate any unverified figures, DOIs, or datasets.
