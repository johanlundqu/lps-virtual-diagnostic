import h5py
import os

wd='C:\\Users\\johlun\\OneDrive - Lund University\\Dokument\\Python Scripts'

if os.getcwd()!=wd:
    os.chdir(wd)

framel=['frame'+ str(i+1) for i in range(10)]

dest_page=1

files=[i for i in os.listdir('V://controlroom/data/20241126') if 'FT' in i]

with h5py.File('V://controlroom/data/20241126/1126DataUnwrapped.hdf','w') as f_dest:
    for file in files:
        with h5py.File('V://controlroom/data/20241126/'+file,'r') as f_src:
            
            kesy=list(f_src.keys())
            kesy2=[i[4:] for i in kesy]
            kesy2.sort(key=int)
            kesy=['page'+i for i in kesy2[:]]
            
            for key in kesy:
                for frame in framel:
                    f_src.copy(f_src[key][frame],f_dest,'page'+str(dest_page))
                    dest_page+=1