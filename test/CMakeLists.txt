set(CEREBRASSTABLEHLO_SOURCE_DIR ${PROJECT_SOURCE_DIR})
set(CEREBRASSTABLEHLO_TOOLS_DIR ${CMAKE_BINARY_DIR}/bin)

configure_lit_site_cfg(
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
  ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
  MAIN_CONFIG
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
)

add_lit_testsuite(check-cerebrasstablehlo
  "Running the CerebrasStableHLO regression tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS cerebrasstablehlo-opt
)
add_lit_testsuites(CEREBRASSTABLEHLO ${CMAKE_CURRENT_SOURCE_DIR}
  DEPENDS cerebrasstablehlo-opt
)
