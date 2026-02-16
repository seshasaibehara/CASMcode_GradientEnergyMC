echo "Installing $1 as gec_mc at ${CONDA_PREFIX}/bin/"
sed "1s|^|#!${CONDA_PREFIX}/bin/python\n# -*- coding: utf-8 -*-\n|" $1 > ${CONDA_PREFIX}/bin/gec_mc
