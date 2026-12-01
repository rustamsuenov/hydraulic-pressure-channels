"""Execute the notebook's Python cells sequentially without a Jupyter server.

Useful for headless runs; all saved text and figures come from actual execution.
Normal Jupyter 'Restart & Run All' is also supported by Experiment.ipynb.
"""
from pathlib import Path
import os, sys, io, contextlib, traceback, base64
import nbformat
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
os.chdir(root)
path=root/'Experiment.ipynb'
nb=nbformat.read(path,as_version=4)
namespace={'__name__':'__main__'}
cell_outputs=[]
def capture_figures(*args,**kwargs):
    for number in plt.get_fignums():
        fig=plt.figure(number)
        b=io.BytesIO();fig.savefig(b,format='png',bbox_inches='tight')
        cell_outputs.append(nbformat.v4.new_output('display_data',
            data={'image/png':base64.b64encode(b.getvalue()).decode(),'text/plain':'Figure produced by executed Python code'},metadata={}))
    plt.close('all')
plt.show=capture_figures
count=0
try:
    for index,cell in enumerate(nb.cells):
        if cell.cell_type!='code':continue
        count+=1;cell.execution_count=count;cell.outputs=[];cell_outputs=[]
        stream=io.StringIO()
        print(f'Executing cell {count}',flush=True)
        try:
            with contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):
                exec(compile(cell.source,f'Experiment.ipynb:cell_{count}','exec'),namespace)
        except Exception as e:
            if stream.getvalue():cell.outputs.append(nbformat.v4.new_output('stream',name='stdout',text=stream.getvalue()))
            cell.outputs.append(nbformat.v4.new_output('error',ename=type(e).__name__,evalue=str(e),traceback=traceback.format_exc().splitlines()))
            raise
        if stream.getvalue():cell.outputs.append(nbformat.v4.new_output('stream',name='stdout',text=stream.getvalue()))
        cell.outputs.extend(cell_outputs)
        print(stream.getvalue(),flush=True)
        nbformat.write(nb,path)
    nb.metadata['execution_note']='All Python cells actually executed sequentially by run_notebook.py; Jupyter TCP/IPC kernels unavailable (socket policy).'
    nbformat.validate(nb)
    print('SUCCESS: all notebook cells executed',flush=True)
finally:
    nbformat.write(nb,path)
