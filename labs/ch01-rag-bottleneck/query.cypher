MATCH (e:Executive {name: 'CFO'})
      -[*1..3]->            // walk 1 to 3 relationship hops
      (m:MarketCondition)
RETURN e, m
// the relationships ARE the retrieval
