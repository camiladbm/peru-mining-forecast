"""
Download RAISG layers for the basin model from WRI's public ArcGIS mirror (gis.wri.org, Amazon_Mining).
Run from the repository root:  python src/download_raisg.py

  raisg_concessions.geojson           legal mining concessions and applications (RAISG; national cadastres,
                                      mostly 2013-2018: DNPM 2018, INGEMMET 2018, ARCOM 2018, SERGEOTECMIN 2013,
                                      GGMC applications up to 2016). No French Guiana; 11 polygons in Suriname.
  raisg_indigenous_territories.geojson indigenous territories (RAISG 2018). No Suriname.

Only the attributes needed for features are kept (no applicant names). Geometries are simplified to
~100 m (maxAllowableOffset 0.001 degrees). Use: RAISG licence, cite "RAISG, Red Amazonica de Informacion
Socioambiental Georreferenciada" (https://www.raisg.org/en/terms-of-use/).
"""
import os

from download_ingemmet import OUT, download

WRI = "https://gis.wri.org/server/rest/services/Amazon_Mining"


def main():
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(f"{OUT}/raisg_concessions.geojson"):
        download("Mining_RAISG/MapServer/0", "raisg_concessions.geojson", host=WRI, order="OBJECTID",
                 fields="pais,leyenda,tipo_minerio,Permit_Typ,Status", offset=0.001)
    if not os.path.exists(f"{OUT}/raisg_indigenous_territories.geojson"):
        download("Indigenous_territories_RAISG/MapServer/0", "raisg_indigenous_territories.geojson",
                 host=WRI, order="OBJECTID", fields="pais,categoria,status", offset=0.001)


if __name__ == "__main__":
    main()
