      SUBROUTINE SLARRBTGK_STURM_SLOW( N, D, LLD, X, CNT )
*
*     NaN-safe scalar recurrence, identical to SLARRB's original slow
*     path.  It is split out only so each lane of SLARRBTGK_STURM4 can use it.
*
      INTEGER            N, CNT
      REAL   D( * ), LLD( * ), X
      INTEGER            J
      REAL   DPLUS, S, TMP
*
      CNT = 0
      S = -X
      DO 10 J = 1, N - 1
         DPLUS = D( J ) + S
         IF( DPLUS.LT.0.0E0 ) CNT = CNT + 1
         TMP = LLD( J ) / DPLUS
         IF( TMP.EQ.0.0E0 ) THEN
            S = LLD( J ) - X
         ELSE
            S = S*TMP - X
         END IF
   10 CONTINUE
      DPLUS = D( N ) + S
      IF( DPLUS.LT.0.0E0 ) CNT = CNT + 1
      RETURN
      END
